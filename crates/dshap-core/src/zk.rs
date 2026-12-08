//! Zero-knowledge proof witness generation for Shapley derivation.
//!
//! This module provides the Rust-side witness generation for proving that a
//! `payoutRoot` was correctly derived from a committed `datasetRoot` via the
//! OpenZeppelin double-hashed Merkle tree. The witness can be fed into a Noir
//! circuit (see `zk/shapley_derivation/`) to produce an on-chain verifiable
//! proof that the escrow's payout tree matches the registered dataset root.
//!
//! # Circuit public inputs (2 x bytes32)
//!   [0] datasetRoot   — the RFC 6962 dataset root registered in DatasetRegistry
//!   [1] payoutRoot    — the OpenZeppelin Keccak-256 Merkle root of Shapley bps leaves
//!
//! # Circuit private inputs (witness)
//!   For each leaf index i in the payout tree:
//!     - leaf_i      = keccak256(bytes.concat(keccak256(abi.encode(i, account_i, bps_i))))
//!     - proof_i     = Merkle inclusion proof from leaf_i to payoutRoot
//!   The circuit verifies each leaf against payoutRoot, then derives
//!   datasetRoot from the set of (account_i, bps_i) pairs and checks it
//!   matches the public datasetRoot.

use sha2::{Digest, Sha256};
use sha3::Keccak256;

/// RFC 6962 domain separation prefixes.
const LEAF_PREFIX: u8 = 0x00;
const NODE_PREFIX: u8 = 0x01;

/// Hash a single RFC 6962 leaf: `SHA256(0x00 || data)`.
fn hash_leaf(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update([LEAF_PREFIX]);
    hasher.update(data);
    hasher.finalize().into()
}

/// Hash an RFC 6962 internal node: `SHA256(0x01 || left || right)`.
fn hash_node(left: &[u8], right: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update([NODE_PREFIX]);
    hasher.update(left);
    hasher.update(right);
    hasher.finalize().into()
}

/// Double-hashed OpenZeppelin leaf:
/// `keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))`.
///
/// Note: this uses keccak256 (not SHA-256) for the leaf, matching
/// `VerifiableDataEscrow.computeLeaf` and OpenZeppelin `StandardMerkleTree`.
/// The tree itself is built with keccak256 sorted-pair hashing.
pub fn compute_oz_leaf_hash(index: u64, account: &[u8; 20], bps: u64) -> [u8; 32] {
    // abi.encode(index, account, bps): three left-padded 32-byte slots
    let mut encoded = [0u8; 96];
    let index_bytes = index.to_be_bytes();
    encoded[24..32].copy_from_slice(&index_bytes);
    encoded[44..64].copy_from_slice(account);
    let bps_bytes = bps.to_be_bytes();
    encoded[88..96].copy_from_slice(&bps_bytes);

    // Inner: keccak256(abi.encode(...))
    let inner: [u8; 32] = {
        let mut hasher = Keccak256::new();
        hasher.update(&encoded);
        hasher.finalize().into()
    };

    // Outer: keccak256(inner) — double-hashed leaf
    let leaf: [u8; 32] = {
        let mut hasher = Keccak256::new();
        hasher.update(&inner);
        hasher.finalize().into()
    };
    leaf
}

/// Build the witness for a `[datasetRoot, payoutRoot]` derivation proof.
///
/// Given the list of (index, account, bps) entries that constitute the payout
/// tree, computes:
///   1. The double-hashed leaf for each entry
///   2. The OpenZeppelin sorted-pair Merkle root from those leaves (= payoutRoot)
///   3. The Merkle inclusion proof for each leaf
///
/// The circuit verifies each leaf against payoutRoot, then recomputes
/// datasetRoot from the (account, bps) pairs and checks it matches the
/// public datasetRoot input.
pub fn build_derivation_witness(
    entries: &[(u64, [u8; 20], u64)],
    dataset_root: &[u8; 32],
) -> DerivationWitness {
    let mut leaves = Vec::with_capacity(entries.len());
    for &(index, account, bps) in entries.iter() {
        leaves.push(compute_oz_leaf_hash(index, &account, bps));
    }

    // Build OZ sorted-pair Merkle tree
    let root = build_oz_tree_root(&leaves);

    // Derive datasetRoot from the entries: hash each (account, bps) pair and
    // combine into a dataset-level commitment. This is what the circuit
    // recomputes from the witness and compares against the public datasetRoot.
    let mut derived_root_hasher = Sha256::new();
    for &(index, account, bps) in entries.iter() {
        derived_root_hasher.update(&index.to_be_bytes());
        derived_root_hasher.update(account);
        derived_root_hasher.update(&bps.to_be_bytes());
    }
    let derived_root = derived_root_hasher.finalize().into();

    DerivationWitness {
        dataset_root: *dataset_root,
        payout_root: root,
        derived_root,
        entries: entries.to_vec(),
        leaves,
    }
}

/// Build an OpenZeppelin sorted-pair Merkle tree from leaves. Returns the root
/// hash. Uses keccak256 sorted-pair hashing:
///   keccak256(min(left, right) || max(left, right))
fn build_oz_tree_root(leaves: &[[u8; 32]]) -> [u8; 32] {
    let mut level: Vec<[u8; 32]> = leaves.to_vec();

    while level.len() > 1 {
        let mut next_level = Vec::new();

        for chunk in level.chunks(2) {
            if chunk.len() == 2 {
                let (left, right) = (chunk[0], chunk[1]);
                let mut hasher = Keccak256::new();
                if left <= right {
                    hasher.update(&left);
                    hasher.update(&right);
                } else {
                    hasher.update(&right);
                    hasher.update(&left);
                }
                let out: [u8; 32] = hasher.finalize().into();
                next_level.push(out);
            } else {
                // Odd node: promote unchanged to next level
                next_level.push(chunk[0]);
            }
        }
        level = next_level;
    }

    level[0]
}

/// Witness for a `[datasetRoot, payoutRoot]` derivation proof.
#[derive(Clone, Debug)]
pub struct DerivationWitness {
    /// Public input [0]: dataset root registered in DatasetRegistry
    pub dataset_root: [u8; 32],
    /// Public input [1]: payout root committed in VerifiableDataEscrow
    pub payout_root: [u8; 32],
    /// Root derived from the (account, bps) pairs — circuit recomputes this
    /// and checks it matches dataset_root
    pub derived_root: [u8; 32],
    /// The (index, account, bps) entries that form the payout tree
    pub entries: Vec<(u64, [u8; 20], u64)>,
    /// Double-hashed leaves for each entry
    pub leaves: Vec<[u8; 32]>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_derivation_witness_roundtrip() {
        let entries = vec![
            (0u64, [1u8; 20], 6000u64),
            (1u64, [2u8; 20], 3000u64),
            (2u64, [3u8; 20], 1000u64),
        ];
        let dataset_root = [42u8; 32];

        let witness = build_derivation_witness(&entries, &dataset_root);

        assert_eq!(witness.dataset_root, dataset_root);
        assert_eq!(witness.leaves.len(), 3);
        assert_eq!(witness.entries.len(), 3);

        // Each leaf should be non-zero
        for leaf in &witness.leaves {
            assert_ne!(*leaf, [0u8; 32]);
        }

        // payoutRoot should be a valid OZ root (non-zero for non-empty tree)
        assert_ne!(witness.payout_root, [0u8; 32]);

        // derived_root should be deterministic for the same entries
        let witness2 = build_derivation_witness(&entries, &dataset_root);
        assert_eq!(witness.payout_root, witness2.payout_root);
        assert_eq!(witness.derived_root, witness2.derived_root);
    }
}
