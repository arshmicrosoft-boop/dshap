//! RFC 6962-compatible Merkle tree with inclusion proofs.
//!
//! Bit-compatible with the Python `dshap.manifest` module:
//! - `leaf(record) = SHA256(0x00 || row_sha256_bytes)`
//! - `node(l, r)   = SHA256(0x01 || l || r)`
//! - Tree splits at the largest power of two strictly below the leaf count.
//! - Empty tree root = `SHA256("")`; a single leaf is itself.
//! - Leaves are sorted by `row_id` before the root is computed.

use crate::error::{DshapCoreError, Result};
use crate::hash::sha256;

const LEAF_PREFIX: u8 = 0x00;
const NODE_PREFIX: u8 = 0x01;

/// One sibling step on the path from a leaf to the root.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MerkleProofStep {
    /// Whether the sibling is the left or right child at this level.
    pub side: String, // "left" or "right"
    /// Hex SHA-256 of the sibling subtree.
    pub hash: String,
}

/// A complete inclusion proof for one row.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct MerkleProof {
    /// The row hash being proved.
    pub row_sha256: String,
    /// Sibling steps from leaf to root.
    pub steps: Vec<MerkleProofStep>,
    /// The Merkle root.
    pub root: String,
}

/// Compute the RFC 6962 Merkle root over a list of row SHA-256 hex digests.
///
/// Rows must already be sorted by `row_id`; this function does not re-sort.
pub fn merkle_root(row_sha256: &[String]) -> Result<String> {
    if row_sha256.is_empty() {
        return Ok(hex::encode(sha256(b"")));
    }
    let leaves: Vec<[u8; 32]> = row_sha256
        .iter()
        .map(|h| leaf_hash(h))
        .collect::<Result<Vec<_>>>()?;
    Ok(hex::encode(root_from_hashes(&leaves)))
}

/// Hash a single leaf from its row SHA-256 hex digest.
fn leaf_hash(row_sha256_hex: &str) -> Result<[u8; 32]> {
    let raw = hex::decode(row_sha256_hex)
        .map_err(|e| DshapCoreError::Merkle(format!("row hash is not hex: {e}")))?;
    if raw.len() != 32 {
        return Err(DshapCoreError::Merkle(format!(
            "row hash {row_sha256_hex} is not a SHA-256 digest (got {} bytes)",
            raw.len()
        )));
    }
    let mut prefixed = Vec::with_capacity(33);
    prefixed.push(LEAF_PREFIX);
    prefixed.extend_from_slice(&raw);
    Ok(sha256(&prefixed))
}

/// Hash an internal node from two child hashes.
fn node_hash(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut prefixed = Vec::with_capacity(65);
    prefixed.push(NODE_PREFIX);
    prefixed.extend_from_slice(left);
    prefixed.extend_from_slice(right);
    sha256(&prefixed)
}

/// Largest power of two strictly below `count` (RFC 6962 split point).
fn split_point(count: usize) -> usize {
    1 << ((count - 1).ilog2())
}

/// Recursively compute the root from a list of leaf hashes.
fn root_from_hashes(leaves: &[[u8; 32]]) -> [u8; 32] {
    match leaves.len() {
        1 => leaves[0],
        _ => {
            let split = split_point(leaves.len());
            let left = root_from_hashes(&leaves[..split]);
            let right = root_from_hashes(&leaves[split..]);
            node_hash(&left, &right)
        }
    }
}

/// Generate an inclusion proof for the row at `index`.
pub fn merkle_proof(row_sha256: &[String], index: usize) -> Result<MerkleProof> {
    if index >= row_sha256.len() {
        return Err(DshapCoreError::Merkle(format!(
            "row index {index} outside a tree of {} leaves",
            row_sha256.len()
        )));
    }
    let leaves: Vec<[u8; 32]> = row_sha256
        .iter()
        .map(|h| leaf_hash(h))
        .collect::<Result<Vec<_>>>()?;
    let row_sha256_hex = row_sha256[index].clone();
    let root = hex::encode(root_from_hashes(&leaves));
    let steps = proof_steps(&leaves, index)?;
    Ok(MerkleProof {
        row_sha256: row_sha256_hex,
        steps,
        root,
    })
}

/// Recursively build proof steps for `index`.
fn proof_steps(leaves: &[[u8; 32]], index: usize) -> Result<Vec<MerkleProofStep>> {
    if leaves.len() == 1 {
        return Ok(Vec::new());
    }
    let split = split_point(leaves.len());
    let steps = if index < split {
        let mut sub = proof_steps(&leaves[..split], index)?;
        let right_root = hex::encode(root_from_hashes(&leaves[split..]));
        sub.push(MerkleProofStep {
            side: "right".to_string(),
            hash: right_root,
        });
        sub
    } else {
        let mut sub = proof_steps(&leaves[split..], index - split)?;
        let left_root = hex::encode(root_from_hashes(&leaves[..split]));
        sub.push(MerkleProofStep {
            side: "left".to_string(),
            hash: left_root,
        });
        sub
    };
    Ok(steps)
}

/// Verify an inclusion proof against a root.
pub fn verify_inclusion(row_sha256: &str, proof: &MerkleProof, root: &str) -> Result<bool> {
    let current = leaf_hash(row_sha256)?;
    let mut state = current;
    for step in &proof.steps {
        let sibling = hex::decode(&step.hash)
            .map_err(|e| DshapCoreError::Merkle(format!("proof hash is not hex: {e}")))?;
        if sibling.len() != 32 {
            return Err(DshapCoreError::Merkle(
                "proof hash is not a SHA-256 digest".to_string(),
            ));
        }
        let sibling_arr: [u8; 32] = sibling.try_into().unwrap();
        state = match step.side.as_str() {
            "left" => node_hash(&sibling_arr, &state),
            "right" => node_hash(&state, &sibling_arr),
            other => {
                return Err(DshapCoreError::Merkle(format!(
                    "unknown proof side {other:?}"
                )));
            }
        };
    }
    let computed = hex::encode(state);
    Ok(computed == root)
}

/// High-level Merkle tree builder that sorts rows by `row_id` and produces
/// both the root and per-row proofs.
#[derive(Debug, Clone)]
pub struct MerkleTree {
    /// Row identifiers, sorted.
    pub row_ids: Vec<String>,
    /// Row SHA-256 hex digests, parallel to `row_ids` and sorted by row_id.
    pub row_sha256: Vec<String>,
    /// The Merkle root hex digest.
    pub root: String,
}

impl MerkleTree {
    /// Build a tree from `(row_id, row_sha256)` pairs.
    pub fn build(pairs: Vec<(String, String)>) -> Result<Self> {
        let mut pairs = pairs;
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        let row_ids: Vec<String> = pairs.iter().map(|(id, _)| id.clone()).collect();
        let row_sha256: Vec<String> = pairs.iter().map(|(_, h)| h.clone()).collect();
        let root = merkle_root(&row_sha256)?;
        Ok(Self {
            row_ids,
            row_sha256,
            root,
        })
    }

    /// Return the inclusion proof for `row_id`.
    pub fn proof_for(&self, row_id: &str) -> Result<MerkleProof> {
        let index = self
            .row_ids
            .iter()
            .position(|id| id == row_id)
            .ok_or_else(|| DshapCoreError::Merkle(format!("row_id {row_id} not in tree")))?;
        merkle_proof(&self.row_sha256, index)
    }

    /// Number of leaves.
    pub fn len(&self) -> usize {
        self.row_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.row_ids.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_leaves(n: usize) -> Vec<String> {
        (0..n)
            .map(|i| format!("{:064x}", i))
            .collect()
    }

    #[test]
    fn empty_tree_root_is_sha256_of_empty() {
        let root = merkle_root(&[]).unwrap();
        assert_eq!(root, hex::encode(sha256(b"")));
    }

    #[test]
    fn single_leaf_is_itself() {
        let leaves = vec!["ab".repeat(32)];
        let root = merkle_root(&leaves).unwrap();
        let expected = hex::encode(leaf_hash(&leaves[0]).unwrap());
        assert_eq!(root, expected);
    }

    #[test]
    fn proof_verifies() {
        let leaves = make_leaves(17);
        let root = merkle_root(&leaves).unwrap();
        for i in 0..leaves.len() {
            let proof = merkle_proof(&leaves, i).unwrap();
            assert!(verify_inclusion(&leaves[i], &proof, &root).unwrap());
        }
    }

    #[test]
    fn tampered_proof_fails() {
        let leaves = make_leaves(8);
        let root = merkle_root(&leaves).unwrap();
        let proof = merkle_proof(&leaves, 3).unwrap();
        // Wrong row hash should fail verification
        let res = verify_inclusion(&"ff".repeat(64), &proof, &root);
        assert!(res.is_err());
        // Wrong root should return false, not error
        assert!(!verify_inclusion(&leaves[3], &proof, &"ff".repeat(64)).unwrap());
    }

    #[test]
    fn tree_sorts_by_row_id() {
        let pairs = vec![
            ("row-000002".to_string(), "22".repeat(32)),
            ("row-000000".to_string(), "00".repeat(32)),
            ("row-000001".to_string(), "11".repeat(32)),
        ];
        let tree = MerkleTree::build(pairs).unwrap();
        assert_eq!(tree.row_ids, vec!["row-000000", "row-000001", "row-000002"]);
        assert!(!tree.root.is_empty());
    }
}
