//! OpenZeppelin-compatible Merkle commitments (Keccak-256, sorted pairs).
//!
//! This module is the **only** place in the workspace that constructs a Merkle
//! tree whose proofs are verified on-chain by
//! `@openzeppelin/contracts/utils/cryptography/MerkleProof`. It exists because
//! three incompatible schemes previously coexisted - RFC 6962 SHA-256,
//! `keccak256(abi.encode(..))` leaves under an RFC 6962 `0x01 || l || r`
//! interior, and a fixed-depth Poseidon tree for ZK - and a root from one could
//! be handed to a verifier expecting another. That always reverts at runtime and
//! never at compile time.
//!
//! ## Scheme
//!
//! * `internal(a, b) = keccak256(min(a,b) || max(a,b))` - byte-lexicographic
//!   order, exactly OpenZeppelin's `MerkleProof._hashPair`.
//! * Tree shape: split at the largest power of two strictly below the leaf
//!   count (the RFC 6962 shape). Any shape verifies identically under
//!   `processProof`; this one is chosen because it admits a binary-counter
//!   accumulator, so roots can be built in `O(log N)` memory *and* are invariant
//!   to how the input was chunked.
//! * Leaves are supplied pre-hashed ([`payout_leaf`], [`leaf_from_content`])
//!   with no domain prefix, matching OZ's convention of hashing leaves
//!   off-tree.
//!
//! Because `processProof` sorts every pair it folds, a proof is just a list of
//! sibling hashes; there are no left/right direction bits to get wrong.

use crate::error::{DshapCoreError, Result};
use crate::hash::{keccak256, keccak256_1x64};

/// A 32-byte commitment.
pub type Hash = [u8; 32];

/// A 20-byte EVM address.
pub type Address = [u8; 20];

/// Hash an internal node the way OpenZeppelin does: sort the two children, then
/// Keccak-256 the 64-byte concatenation.
#[inline]
pub fn hash_pair(a: &Hash, b: &Hash) -> Hash {
    if a <= b {
        keccak256_1x64(None, a, b)
    } else {
        keccak256_1x64(None, b, a)
    }
}

/// Hash one leaf from raw content (no domain prefix, OZ convention).
#[inline]
pub fn leaf_from_content(content: &[u8]) -> Hash {
    keccak256(content)
}

/// Largest power of two strictly below `count`.
#[inline]
fn split_point(count: usize) -> usize {
    debug_assert!(count >= 2);
    1 << ((count - 1).ilog2())
}

/// Merkle root over `leaves` using the sorted-pair scheme.
///
/// An empty tree hashes to `keccak256("")`, the sentinel an OZ verification
/// against an empty tree compares to.
pub fn root(leaves: &[Hash]) -> Hash {
    match leaves.len() {
        0 => keccak256(b""),
        1 => leaves[0],
        n => {
            let split = split_point(n);
            hash_pair(&root(&leaves[..split]), &root(&leaves[split..]))
        }
    }
}

/// Inclusion proof (sibling hashes, leaf-to-root) for `index`.
pub fn proof(leaves: &[Hash], index: usize) -> Result<Vec<Hash>> {
    if index >= leaves.len() {
        return Err(DshapCoreError::Merkle(format!(
            "index {index} is outside a tree of {} leaves",
            leaves.len()
        )));
    }
    let mut siblings = Vec::with_capacity(usize::BITS as usize);
    collect_siblings(leaves, index, &mut siblings);
    Ok(siblings)
}

fn collect_siblings(leaves: &[Hash], index: usize, out: &mut Vec<Hash>) {
    if leaves.len() <= 1 {
        return;
    }
    let split = split_point(leaves.len());
    if index < split {
        collect_siblings(&leaves[..split], index, out);
        out.push(root(&leaves[split..]));
    } else {
        collect_siblings(&leaves[split..], index - split, out);
        out.push(root(&leaves[..split]));
    }
}

/// Fold a proof exactly as `MerkleProof.processProof` does.
pub fn process_proof(leaf: Hash, proof: &[Hash]) -> Hash {
    let mut computed = leaf;
    for sibling in proof {
        computed = hash_pair(&computed, sibling);
    }
    computed
}

/// Verify an inclusion proof.
pub fn verify(leaf: Hash, proof: &[Hash], expected_root: &Hash) -> bool {
    process_proof(leaf, proof) == *expected_root
}

/// Incremental root over an append-only leaf stream.
///
/// Holds at most one hash per set bit of the leaf count - 64 entries for any
/// real dataset - and produces exactly the same root as [`root`] over the same
/// leaves. That is what makes the on-chain tree streamable: the root depends on
/// the leaf sequence only, never on how the input was chunked.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OzAccumulator {
    /// Perfect-subtree peaks, largest first (their sizes are powers of two).
    peaks: Vec<(Hash, u64)>,
    count: u64,
}

impl OzAccumulator {
    /// Empty accumulator (`keccak256("")`).
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of leaves appended.
    pub fn len(&self) -> u64 {
        self.count
    }

    /// Whether no leaves have been appended.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Append one pre-hashed leaf.
    pub fn push_leaf(&mut self, leaf: Hash) {
        let mut node = leaf;
        let mut size = 1u64;
        while let Some((right_hash, right_size)) = self.peaks.last().copied() {
            if right_size != size {
                break;
            }
            self.peaks.pop();
            node = hash_pair(&right_hash, &node);
            size *= 2;
        }
        self.peaks.push((node, size));
        self.count += 1;
    }

    /// Current root.
    pub fn root(&self) -> Hash {
        if self.peaks.is_empty() {
            return keccak256(b"");
        }
        let mut acc = self.peaks[self.peaks.len() - 1].0;
        for (hash, _) in self.peaks[..self.peaks.len() - 1].iter().rev() {
            acc = hash_pair(hash, &acc);
        }
        acc
    }

    /// Current root as lowercase hex.
    pub fn root_hex(&self) -> String {
        hex::encode(self.root())
    }

    /// Peaks as `(hex, size)` pairs, for checkpoint persistence.
    pub fn peaks_hex(&self) -> Vec<(String, u64)> {
        self.peaks
            .iter()
            .map(|(hash, size)| (hex::encode(hash), *size))
            .collect()
    }

    /// Rebuild an accumulator from persisted peaks.
    ///
    /// Validates the shape (strictly decreasing powers of two) so a corrupted
    /// checkpoint cannot yield a plausible-but-wrong root.
    pub fn from_peaks_hex(peaks: &[(String, u64)]) -> Result<Self> {
        let mut out = Self::new();
        let mut previous: Option<u64> = None;
        for (hex_hash, size) in peaks {
            if *size == 0 || !size.is_power_of_two() {
                return Err(DshapCoreError::Ingestion(format!(
                    "checkpoint peak size {size} is not a power of two"
                )));
            }
            if let Some(prev) = previous {
                if *size >= prev {
                    return Err(DshapCoreError::Ingestion(
                        "checkpoint peaks are not in decreasing size order".to_string(),
                    ));
                }
            }
            previous = Some(*size);
            out.peaks.push((parse_hash32(hex_hash)?, *size));
            out.count += *size;
        }
        Ok(out)
    }
}

/// The canonical payout leaf:
/// `keccak256(abi.encodePacked(uint32 index, address contributor, bytes32 datasetId, uint16 bps))`.
///
/// * `index` disambiguates contributors that own several rows and keys the
///   on-chain `BitMaps` claim bitmap (256 claims per storage word).
/// * `contributor` is a real 20-byte address, so the leaf the Rust bridge emits
///   is byte-identical to the leaf Solidity recomputes from calldata.
/// * `datasetId` prevents replaying a leaf against another dataset's escrow.
/// * `bps` is `uint16`: the 0..=10 000 bound is enforced before encoding, and 2
///   bytes instead of 32 saves a word of hashing per claim.
///
/// `abi.encodePacked` over fixed-size, distinct static types is unambiguous, so
/// no two distinct tuples can collide here.
pub fn payout_leaf(index: u32, contributor: &Address, dataset_id: &Hash, bps: u16) -> Hash {
    debug_assert!(bps <= 10_000, "bps must be within 0..=10000");
    let mut buf = [0u8; 58];
    buf[0..4].copy_from_slice(&index.to_be_bytes());
    buf[4..24].copy_from_slice(contributor);
    buf[24..56].copy_from_slice(dataset_id);
    buf[56..58].copy_from_slice(&bps.to_be_bytes());
    keccak256(&buf)
}

/// Parse a 20-byte hex address, with or without a `0x` prefix.
pub fn parse_address(s: &str) -> Result<Address> {
    let clean = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s);
    if clean.len() != 40 {
        return Err(DshapCoreError::InvalidInput(format!(
            "address {s:?} must be 20 bytes (40 hex characters)"
        )));
    }
    let raw = hex::decode(clean)
        .map_err(|e| DshapCoreError::InvalidInput(format!("address {s:?} is not hex: {e}")))?;
    let mut out = [0u8; 20];
    out.copy_from_slice(&raw);
    Ok(out)
}

/// Parse a 32-byte hex hash, with or without a `0x` prefix.
pub fn parse_hash32(s: &str) -> Result<Hash> {
    let clean = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or(s);
    if clean.len() != 64 {
        return Err(DshapCoreError::InvalidInput(format!(
            "hash {s:?} must be 32 bytes (64 hex characters)"
        )));
    }
    let raw = hex::decode(clean)
        .map_err(|e| DshapCoreError::InvalidInput(format!("hash {s:?} is not hex: {e}")))?;
    let mut out = [0u8; 32];
    out.copy_from_slice(&raw);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaves(n: usize) -> Vec<Hash> {
        (0..n).map(|i| keccak256(&i.to_be_bytes())).collect()
    }

    #[test]
    fn accumulator_matches_batch_root_at_every_size() {
        let all = leaves(130);
        for n in 0..=all.len() {
            let mut acc = OzAccumulator::new();
            for leaf in &all[..n] {
                acc.push_leaf(*leaf);
            }
            assert_eq!(acc.len(), n as u64);
            assert_eq!(
                acc.root(),
                root(&all[..n]),
                "accumulator diverged from batch root at n={n}"
            );
        }
    }

    #[test]
    fn every_proof_verifies_and_tampering_fails() {
        for n in 0..=65usize {
            let lv = leaves(n);
            let r = root(&lv);
            for i in 0..n {
                let p = proof(&lv, i).unwrap();
                assert!(verify(lv[i], &p, &r), "proof failed at n={n} i={i}");
                let mut bad = lv[i];
                bad[0] ^= 1;
                assert!(!verify(bad, &p, &r), "tampered leaf verified at n={n}");
            }
        }
    }

    #[test]
    fn proofs_roundtrip_through_checkpoint_peaks() {
        let lv = leaves(37);
        let mut acc = OzAccumulator::new();
        for leaf in &lv {
            acc.push_leaf(*leaf);
        }
        let restored = OzAccumulator::from_peaks_hex(&acc.peaks_hex()).unwrap();
        assert_eq!(restored.root(), acc.root());
        assert_eq!(restored.len(), acc.len());
        assert_eq!(restored, acc);
    }

    #[test]
    fn malformed_peak_sets_are_rejected() {
        assert!(OzAccumulator::from_peaks_hex(&[("00".repeat(32), 3)]).is_err());
        let a = "11".repeat(32);
        let b = "22".repeat(32);
        assert!(OzAccumulator::from_peaks_hex(&[(a.clone(), 4), (b.clone(), 4)]).is_err());
        assert!(OzAccumulator::from_peaks_hex(&[(a, 2), (b, 4)]).is_err());
        assert!(OzAccumulator::from_peaks_hex(&[("11".repeat(31), 1)]).is_err());
    }

    #[test]
    fn payout_leaf_matches_packed_encoding() {
        let contributor = [0x11u8; 20];
        let dataset_id = [0x22u8; 32];
        let mut packed = Vec::new();
        packed.extend_from_slice(&7u32.to_be_bytes());
        packed.extend_from_slice(&contributor);
        packed.extend_from_slice(&dataset_id);
        packed.extend_from_slice(&6000u16.to_be_bytes());
        assert_eq!(packed.len(), 58);
        assert_eq!(
            payout_leaf(7, &contributor, &dataset_id, 6000),
            keccak256(&packed)
        );
    }

    #[test]
    fn payout_leaf_binds_every_field() {
        let a = [0x11u8; 20];
        let d = [0x22u8; 32];
        let base = payout_leaf(1, &a, &d, 5000);
        assert_ne!(base, payout_leaf(2, &a, &d, 5000));
        assert_ne!(base, payout_leaf(1, &[0x12u8; 20], &d, 5000));
        assert_ne!(base, payout_leaf(1, &a, &[0x23u8; 32], 5000));
        assert_ne!(base, payout_leaf(1, &a, &d, 5001));
    }

    #[test]
    fn address_and_hash_parsing_roundtrip() {
        assert_eq!(
            parse_address(&format!("0x{}", "ab".repeat(20))).unwrap(),
            [0xabu8; 20]
        );
        assert_eq!(parse_address(&"CD".repeat(20)).unwrap(), [0xcdu8; 20]);
        assert_eq!(parse_hash32(&"AB".repeat(32)).unwrap(), [0xabu8; 32]);
        assert!(parse_address("0x1234").is_err());
        assert!(parse_hash32(&"zz".repeat(32)).is_err());
    }
}