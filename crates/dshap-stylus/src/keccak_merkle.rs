//! OpenZeppelin-compatible Keccak Merkle verification.
//!
//! The escrow pays out against `payoutRoot`, an OpenZeppelin
//! `StandardMerkleTree` root built from leaves
//!
//! ```text
//! inner = abi.encode(index, account, bps)   // 96 bytes
//! leaf  = keccak256(keccak256(inner))       // double hashed
//! pair  = keccak256(min(a, b) ‖ max(a, b))  // order-independent
//! ```
//!
//! `verification` here reproduces `MerkleProof.verify` byte for byte, which is
//! what makes routing `VerifiableDataEscrow.claim` through a Stylus verifier
//! semantics-preserving rather than a different proof system wearing the same
//! name. The RFC 6962 SHA-256 verifier in [`crate::verify_rfc6962_proof`] is
//! **not** interchangeable with this: different hash function, different leaf
//! domain separation, different tree shape.
//!
//! Note that sorted-pair hashing makes the path order-independent by design
//! (that is OZ's choice, and it is why `index` need not be passed here). A
//! verifier must not additionally sort or de-duplicate the siblings.

use sha3::{Digest, Keccak256};

/// `keccak256(a ‖ b)` over two raw 32-byte words (no length prefix).
fn hash_pair(a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
    let mut hasher = Keccak256::new();
    hasher.update(a);
    hasher.update(b);
    hasher.finalize().into()
}

/// OpenZeppelin sorted-pair node hash.
pub fn oz_hash_pair(a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
    if a <= b {
        hash_pair(a, b)
    } else {
        hash_pair(b, a)
    }
}

/// Double-hashed OpenZeppelin leaf:
/// `keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))`.
///
/// Must stay byte-identical to `VerifiableDataEscrow.computeLeaf` and
/// `dshap_core::provenance::bridge::compute_oz_leaf_hash`.
pub fn compute_oz_leaf_hash(index: u64, account: &[u8; 20], bps: u64) -> [u8; 32] {
    // abi.encode(uint256, address, uint256) is three left-padded 32-byte words.
    let mut encoded = [0u8; 96];
    encoded[24..32].copy_from_slice(&index.to_be_bytes());
    encoded[44..64].copy_from_slice(account);
    encoded[88..96].copy_from_slice(&bps.to_be_bytes());

    let inner: [u8; 32] = {
        let mut hasher = Keccak256::new();
        hasher.update(encoded);
        hasher.finalize().into()
    };

    let mut hasher = Keccak256::new();
    hasher.update(inner);
    hasher.finalize().into()
}

/// Verify an OpenZeppelin `MerkleProof.verify` inclusion proof.
///
/// `root` and `leaf` are the same 32-byte values the Solidity contract holds.
/// Returns `true` only when folding `leaf` through `proof` reproduces `root`.
///
/// An empty proof verifies only when `leaf == root` — that is the single-leaf
/// tree case, and it matches OZ's `processProof` returning the leaf unchanged.
pub fn verify_oz_proof(root: &[u8; 32], leaf: &[u8; 32], proof: &[[u8; 32]]) -> bool {
    let mut computed = *leaf;
    for sibling in proof {
        computed = oz_hash_pair(&computed, sibling);
    }
    &computed == root
}

#[cfg(test)]
mod tests {
    use super::*;

    fn src(hex: &str) -> [u8; 32] {
        let s = hex.trim_start_matches("0x");
        let padded = format!("{s:0>64}");
        let mut out = [0u8; 32];
        for i in 0..32 {
            out[i] = u8::from_str_radix(&padded[i * 2..i * 2 + 2], 16).unwrap();
        }
        out
    }

    fn to_hex(b: &[u8; 32]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    /// Pinned against `cast keccak`, so a change in the leaf layout or the
    /// keccak implementation fails here rather than in production.
    ///
    /// ```text
    /// cast keccak 0x<abi.encode(3, 0x1111…11, 2500)>
    ///   -> 0x672d53d1bc5c306d9d4140813dd89e299906b8fc6efc7cbeaee680e9f50d1aa1
    /// cast keccak 0x672d53d1…
    ///   -> 0x9b0bf6d0366ee6f457abe7d6e95c8b1ab812a89ce893234932c833c8ccd429fd
    /// ```
    #[test]
    fn leaf_hash_matches_pinned_solidity_value() {
        let account = [0x11u8; 20];
        let leaf = compute_oz_leaf_hash(3, &account, 2500);
        assert_eq!(
            to_hex(&leaf),
            "9b0bf6d0366ee6f457abe7d6e95c8b1ab812a89ce893234932c833c8ccd429fd",
            "leaf layout drifted from VerifiableDataEscrow.computeLeaf"
        );
    }

    #[test]
    fn single_leaf_tree() {
        let leaf = compute_oz_leaf_hash(0, &[7u8; 20], 10_000);
        assert!(verify_oz_proof(&leaf, &leaf, &[]));
        assert!(!verify_oz_proof(&leaf, &compute_oz_leaf_hash(0, &[8u8; 20], 10_000), &[]));
    }

    #[test]
    fn two_leaf_tree_order_independent() {
        let a = compute_oz_leaf_hash(0, &[1u8; 20], 5_000);
        let b = compute_oz_leaf_hash(1, &[2u8; 20], 5_000);
        let root = oz_hash_pair(&a, &b);

        assert!(verify_oz_proof(&root, &a, &[b]));
        assert!(verify_oz_proof(&root, &b, &[a]));
        // Sorted-pair hashing means swapping the sibling changes nothing.
        let mut sibling = b;
        sibling.reverse();
        assert!(!verify_oz_proof(&root, &a, &[sibling]));
    }

    #[test]
    fn deeper_tree_roundtrip() {
        let leaves: Vec<[u8; 32]> = (0u8..8)
            .map(|i| compute_oz_leaf_hash(i as u64, &[i + 1; 20], 1_250))
            .collect();

        let mut level = leaves.clone();
        while level.len() > 1 {
            let mut next = Vec::new();
            for chunk in level.chunks(2) {
                if chunk.len() == 2 {
                    next.push(oz_hash_pair(&chunk[0], &chunk[1]));
                } else {
                    next.push(chunk[0]);
                }
            }
            level = next;
        }
        let root = level[0];

        // Rebuild each proof from the level snapshots.
        let mut levels = vec![leaves.clone()];
        while levels.last().unwrap().len() > 1 {
            let current = levels.last().unwrap();
            let mut next = Vec::new();
            for chunk in current.chunks(2) {
                if chunk.len() == 2 {
                    next.push(oz_hash_pair(&chunk[0], &chunk[1]));
                } else {
                    next.push(chunk[0]);
                }
            }
            levels.push(next);
        }

        for (idx, leaf) in leaves.iter().enumerate() {
            let mut pos = idx;
            let mut proof = Vec::new();
            for nodes in levels.iter().take(levels.len() - 1) {
                let sibling = if pos.is_multiple_of(2) {
                    pos + 1
                } else {
                    pos - 1
                };
                if sibling < nodes.len() {
                    proof.push(nodes[sibling]);
                }
                pos /= 2;
            }
            assert!(verify_oz_proof(&root, leaf, &proof), "leaf {idx}");
        }
        let _ = src("0x00");
    }
}
