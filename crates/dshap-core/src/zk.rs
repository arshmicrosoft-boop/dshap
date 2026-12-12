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
//!     - index_i     — leaf index (field element)
//!     - account_i   — contributor address (field element, 20 bytes packed)
//!     - bps_i       — Shapley basis points (field element)
//!     - leaf_i      = keccak256(bytes.concat(keccak256(abi.encode(i, account_i, bps_i))))
//!     - proof_i     = Merkle inclusion proof from leaf_i to payoutRoot
//!   The circuit verifies each leaf against payoutRoot, then derives
//!   datasetRoot from the set of (account_i, bps_i) pairs and checks it
//!   matches the public dataset_root.

use sha2::{Digest, Sha256};
use sha3::Keccak256;

/// Maximum number of leaves supported by the circuit.
pub const MAX_LEAVES: usize = 16;
/// Maximum proof depth supported by the circuit.
pub const MAX_PROOF_DEPTH: usize = 4;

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
        hasher.update(encoded);
        hasher.finalize().into()
    };

    // Outer: keccak256(inner) — double-hashed leaf
    let leaf: [u8; 32] = {
        let mut hasher = Keccak256::new();
        hasher.update(inner);
        hasher.finalize().into()
    };
    leaf
}

/// OpenZeppelin sorted-pair hash: `keccak256(min(left, right) || max(left, right))`.
fn oz_hash_pair(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut hasher = Keccak256::new();
    if left <= right {
        hasher.update(left);
        hasher.update(right);
    } else {
        hasher.update(right);
        hasher.update(left);
    }
    hasher.finalize().into()
}

/// Build an OpenZeppelin sorted-pair Merkle tree from leaves. Returns the root
/// hash. Odd nodes are promoted unchanged to the next level (RFC 6962 style).
fn build_oz_tree_root(leaves: &[[u8; 32]]) -> [u8; 32] {
    let mut level: Vec<[u8; 32]> = leaves.to_vec();

    while level.len() > 1 {
        let mut next_level: Vec<[u8; 32]> = Vec::new();

        for chunk in level.chunks(2) {
            if chunk.len() == 2 {
                next_level.push(oz_hash_pair(&chunk[0], &chunk[1]));
            } else {
                // Odd node: promote unchanged to next level
                next_level.push(chunk[0]);
            }
        }
        level = next_level;
    }

    level[0]
}

/// Build Merkle inclusion proofs for all leaves. Returns one proof per leaf,
/// where each proof is a vector of sibling hashes from leaf to root.
fn build_oz_proofs(leaves: &[[u8; 32]]) -> Vec<Vec<[u8; 32]>> {
    let n = leaves.len();
    let mut proofs: Vec<Vec<[u8; 32]>> = vec![Vec::new(); n];

    if n <= 1 {
        return proofs;
    }

    // Build all levels of the tree, keeping every level for proof construction
    let mut levels: Vec<Vec<[u8; 32]>> = vec![leaves.to_vec()];

    while levels.last().unwrap().len() > 1 {
        let current = levels.last().unwrap();
        let mut next_level: Vec<[u8; 32]> = Vec::new();

        for chunk in current.chunks(2) {
            if chunk.len() == 2 {
                next_level.push(oz_hash_pair(&chunk[0], &chunk[1]));
            } else {
                // Odd node: promote unchanged
                next_level.push(chunk[0]);
            }
        }
        levels.push(next_level);
    }

    // For each leaf, walk up the tree collecting sibling hashes.
    //
    // Both loops index deliberately: `pos` walks the tree while `leaf_idx`
    // addresses a *different* array (`proofs`), and `level_idx` addresses
    // `levels` from the inside of that walk. Rewriting either as an iterator
    // would need the index anyway (clippy's own suggestion reintroduces it).
    #[allow(clippy::needless_range_loop)]
    for leaf_idx in 0..n {
        let mut pos = leaf_idx;
        #[allow(clippy::needless_range_loop)]
        for level_idx in 0..levels.len() - 1 {
            let current_level = &levels[level_idx];
            let is_left = pos % 2 == 0;
            let sibling_pos = if is_left { pos + 1 } else { pos - 1 };

            if sibling_pos < current_level.len() {
                proofs[leaf_idx].push(current_level[sibling_pos]);
            }

            pos /= 2;
        }
    }

    proofs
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
    /// Merkle inclusion proofs for each leaf (sibling hashes)
    pub proofs: Vec<Vec<[u8; 32]>>,
    /// Number of proof nodes per leaf
    pub proof_lengths: Vec<u64>,
}

/// Build the complete witness for a `[datasetRoot, payoutRoot]` derivation proof.
///
/// Given the list of (index, account, bps) entries that constitute the payout
/// tree, computes:
///   1. The double-hashed leaf for each entry
///   2. The OpenZeppelin sorted-pair Merkle root (= payoutRoot)
///   3. The Merkle inclusion proof for each leaf
///   4. The dataset root derived from (index, account, bps) pairs
pub fn build_derivation_witness(
    entries: &[(u64, [u8; 20], u64)],
    dataset_root: &[u8; 32],
) -> DerivationWitness {
    assert!(
        entries.len() <= MAX_LEAVES,
        "too many entries for circuit: {} > {}",
        entries.len(),
        MAX_LEAVES
    );

    let mut leaves = Vec::with_capacity(entries.len());
    for &(index, account, bps) in entries.iter() {
        leaves.push(compute_oz_leaf_hash(index, &account, bps));
    }

    // Build OZ sorted-pair Merkle tree
    let root = build_oz_tree_root(&leaves);

    // Build Merkle inclusion proofs for each leaf
    let proofs = build_oz_proofs(&leaves);
    let proof_lengths: Vec<u64> = proofs.iter().map(|p| p.len() as u64).collect();

    // Derive datasetRoot from the (account, bps) pairs
    let mut derived_root_hasher = Sha256::new();
    for &(index, account, bps) in entries.iter() {
        derived_root_hasher.update(index.to_be_bytes());
        derived_root_hasher.update(account);
        derived_root_hasher.update(bps.to_be_bytes());
    }
    let derived_root = derived_root_hasher.finalize().into();

    DerivationWitness {
        dataset_root: *dataset_root,
        payout_root: root,
        derived_root,
        entries: entries.to_vec(),
        leaves,
        proofs,
        proof_lengths,
    }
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

        // Each leaf should have a non-empty proof (for multi-leaf trees)
        for proof in &witness.proofs {
            assert!(!proof.is_empty());
        }

        // derived_root should be deterministic for the same entries
        let witness2 = build_derivation_witness(&entries, &dataset_root);
        assert_eq!(witness.payout_root, witness2.payout_root);
        assert_eq!(witness.derived_root, witness2.derived_root);
    }

    #[test]
    fn verify_oz_proof_roundtrip() {
        // Verify that proofs produced by build_oz_proofs actually verify
        // against the root using the same oz_hash_pair function.
        let entries = vec![
            (0u64, [1u8; 20], 6000u64),
            (1u64, [2u8; 20], 3000u64),
            (2u64, [3u8; 20], 1000u64),
            (3u64, [4u8; 20], 2000u64),
        ];
        let dataset_root = [42u8; 32];

        let witness = build_derivation_witness(&entries, &dataset_root);

        for i in 0..entries.len() {
            let leaf = witness.leaves[i];
            let proof = &witness.proofs[i];

            // Walk the proof up to the root
            let mut current = leaf;
            for sibling in proof.iter() {
                let (left, right) = if current <= *sibling {
                    (current, *sibling)
                } else {
                    (*sibling, current)
                };
                current = oz_hash_pair(&left, &right);
            }

            assert_eq!(current, witness.payout_root, "proof for leaf {} failed", i);
        }
    }
}
