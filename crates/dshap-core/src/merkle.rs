//! RFC 6962-compatible Merkle tree with inclusion proofs.
//!
//! Bit-compatible with the Python `dshap.manifest` module:
//! - `leaf(record) = SHA256(0x00 || row_sha256_bytes)`
//! - `node(l, r)   = SHA256(0x01 || l || r)`
//! - Tree splits at the largest power of two strictly below the leaf count.
//! - Empty tree root = `SHA256("")`; a single leaf is itself.
//! - Leaves are sorted by `row_id` before the root is computed.
//!
//! All roots are [`Rfc6962Sha256Root`] newtypes so the off-chain manifest
//! root can never be confused with an on-chain `OzKeccak256Root`.

use crate::error::{DshapCoreError, Result};
use crate::hash::sha256;
use crate::types::Rfc6962Sha256Root;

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
/// Returns a [`Rfc6962Sha256Root`] so the off-chain manifest root cannot be
/// confused with an on-chain `OzKeccak256Root`.
///
/// Rows must already be sorted by `row_id`; this function does not re-sort.
pub fn merkle_root(row_sha256: &[String]) -> Result<Rfc6962Sha256Root> {
    if row_sha256.is_empty() {
        return Ok(Rfc6962Sha256Root::from_bytes(sha256(b"")));
    }
    let leaves: Vec<[u8; 32]> = row_sha256
        .iter()
        .map(|h| leaf_hash(h))
        .collect::<Result<Vec<_>>>()?;
    Ok(Rfc6962Sha256Root::from_bytes(root_from_hashes(&leaves)))
}

/// Apply the RFC 6962 leaf prefix to a raw row hash: `SHA256(0x00 || row_hash)`.
///
/// Exposed so a windowed ingester can hash a whole batch of leaves in parallel
/// with rayon before feeding them to the serial [`MerkleAccumulator`] carry.
pub fn leaf_hash_from_row(row_hash: [u8; 32]) -> [u8; 32] {
    let mut prefixed = Vec::with_capacity(33);
    prefixed.push(LEAF_PREFIX);
    prefixed.extend_from_slice(&row_hash);
    sha256(&prefixed)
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
    let root = Rfc6962Sha256Root::from_bytes(root_from_hashes(&leaves));
    let steps = proof_steps(&leaves, index)?;
    Ok(MerkleProof {
        row_sha256: row_sha256_hex,
        steps,
        root: root.to_hex(),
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
pub fn verify_inclusion(
    row_sha256: &str,
    proof: &MerkleProof,
    root: &Rfc6962Sha256Root,
) -> Result<bool> {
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
        // Length is checked above, so this copy is infallible; `try_into()`
        // would have needed an unwrap on a value that came off the wire.
        let mut sibling_arr = [0u8; 32];
        sibling_arr.copy_from_slice(&sibling);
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
    Ok(Rfc6962Sha256Root::from_bytes(state) == *root)
}

/// Incremental RFC 6962 Merkle root accumulator.
///
/// Streams leaves left-to-right and maintains the binary decomposition of the
/// leaf count as a stack of perfect subtree roots. Adding a leaf is amortised
/// `O(1)` (a binary-counter carry), the whole stream is `O(N)` time, and the
/// accumulator holds at most `log2(N)` hashes — `O(log N)` memory regardless of
/// input size. The final `root()` folds the peaks exactly as RFC 6962 splits
/// the tree, so it is bit-identical to [`merkle_root`] over the same leaves.
#[derive(Debug, Clone, Default)]
pub struct MerkleAccumulator {
    /// Peaks in decreasing subtree size: index 0 is the largest perfect
    /// subtree, the last entry the smallest. Sizes are powers of two.
    peaks: Vec<([u8; 32], u64)>,
    count: u64,
}

impl MerkleAccumulator {
    /// Create an empty accumulator (root = `SHA256("")`).
    pub fn new() -> Self {
        Self {
            peaks: Vec::new(),
            count: 0,
        }
    }

    /// Number of leaves appended so far.
    pub fn len(&self) -> u64 {
        self.count
    }

    /// Whether no leaves have been appended.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Append an already-prefixed leaf hash (`SHA256(0x00 || row_hash)`).
    pub fn push_leaf(&mut self, leaf: [u8; 32]) {
        let mut node = leaf;
        let mut size = 1u64;
        // Carry: merge with the current smallest peak while sizes match.
        while let Some((right_hash, right_size)) = self.peaks.last().copied() {
            if right_size != size {
                break;
            }
            self.peaks.pop();
            node = node_hash(&right_hash, &node);
            size *= 2;
        }
        self.peaks.push((node, size));
        self.count += 1;
    }

    /// Append a row hash, applying the RFC 6962 leaf prefix first.
    pub fn push_row_hash(&mut self, row_hash: [u8; 32]) {
        self.push_leaf(leaf_hash_from_row(row_hash));
    }

    /// Current RFC 6962 root. Empty tree returns `SHA256("")`.
    pub fn root(&self) -> [u8; 32] {
        if self.peaks.is_empty() {
            return sha256(b"");
        }
        // Fold from the smallest peak up to the largest. RFC 6962 splits at
        // the largest power of two below the leaf count, so the right subtree
        // is the folded suffix and each earlier peak becomes the left sibling:
        // root = node(peak[0], node(peak[1], ... node(peak[n-2], peak[n-1]))).
        let mut acc = self.peaks[self.peaks.len() - 1].0;
        for (hash, _) in self.peaks[..self.peaks.len() - 1].iter().rev() {
            acc = node_hash(hash, &acc);
        }
        acc
    }

    /// Current root as lowercase hex.
    pub fn root_hex(&self) -> String {
        hex::encode(self.root())
    }

    /// Export the accumulator's frontier as `(hex_hash, size)` pairs, sorted
    /// largest-first. At most `log2(N)` entries — 64 hashes for any real
    /// dataset. This is the compact checkpoint state needed to resume the
    /// accumulator without re-hashing previously processed data.
    pub fn peaks(&self) -> Vec<(String, u64)> {
        self.peaks
            .iter()
            .map(|(hash, size)| (hex::encode(hash), *size))
            .collect()
    }

    /// Rebuild an accumulator from exported peaks. Validates that sizes are
    /// strictly decreasing powers of two.
    pub fn from_peaks(peaks: &[(String, u64)]) -> Result<Self> {
        let mut out = Self::new();
        let mut previous: Option<u64> = None;
        let mut total_count: u64 = 0;
        for (hex_hash, size) in peaks {
            if *size == 0 || !size.is_power_of_two() {
                return Err(DshapCoreError::Merkle(format!(
                    "checkpoint peak size {size} is not a power of two"
                )));
            }
            if let Some(prev) = previous
                && *size >= prev
            {
                return Err(DshapCoreError::Merkle(format!(
                    "checkpoint peaks must be strictly decreasing, got {size} after {prev}"
                )));
            }
            previous = Some(*size);
            total_count += size;
            let bytes = hex::decode(hex_hash)
                .map_err(|e| DshapCoreError::Merkle(format!("invalid peak hash: {e}")))?;
            if bytes.len() != 32 {
                return Err(DshapCoreError::Merkle(format!(
                    "checkpoint peak hash is not 32 bytes (got {})",
                    bytes.len()
                )));
            }
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&bytes);
            out.peaks.push((arr, *size));
        }
        out.count = total_count;
        Ok(out)
    }
}

/// High-level Merkle tree builder that sorts rows by `row_id` and produces
/// both the root and per-row proofs.
#[derive(Debug, Clone)]
pub struct MerkleTree {
    /// Row identifiers, sorted.
    pub row_ids: Vec<String>,
    /// Row SHA-256 hex digests, parallel to `row_ids` and sorted by row_id.
    pub row_sha256: Vec<String>,
    /// The Merkle root as an RFC 6962 SHA-256 root.
    pub root: Rfc6962Sha256Root,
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
        (0..n).map(|i| format!("{:064x}", i)).collect()
    }

    #[test]
    fn empty_tree_root_is_sha256_of_empty() {
        let root = merkle_root(&[]).unwrap();
        assert_eq!(root.to_hex(), hex::encode(sha256(b"")));
    }

    #[test]
    fn single_leaf_is_itself() {
        let leaves = vec!["ab".repeat(32)];
        let root = merkle_root(&leaves).unwrap();
        let expected = hex::encode(leaf_hash(&leaves[0]).unwrap());
        assert_eq!(root.to_hex(), expected);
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
        let wrong = Rfc6962Sha256Root::from_hex(&"ff".repeat(32)).unwrap();
        assert!(!verify_inclusion(&leaves[3], &proof, &wrong).unwrap());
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
        assert_ne!(tree.root.to_hex(), "00".repeat(32));
    }

    #[test]
    fn accumulator_matches_batch_root_for_all_small_sizes() {
        // Every leaf count in [0, 65] exercises a different binary carry
        // pattern, including the powers of two and off-by-one boundaries.
        let leaves = make_leaves(65);
        for n in 0..=leaves.len() {
            let batch = merkle_root(&leaves[..n]).unwrap();
            let mut acc = MerkleAccumulator::new();
            for row_hash in &leaves[..n] {
                let raw = hex::decode(row_hash).unwrap();
                acc.push_row_hash(raw.try_into().unwrap());
            }
            assert_eq!(acc.len(), n as u64, "leaf count drifted at n={n}");
            assert_eq!(acc.root_hex(), batch.to_hex(), "root mismatch at n={n}");
        }
    }

    #[test]
    fn accumulator_matches_batch_root_with_prefix_leaves() {
        // Direct prefixed leaves must equal the same tree built from row hashes.
        let leaves = make_leaves(17);
        let mut acc = MerkleAccumulator::new();
        for row_hash in &leaves {
            let raw: [u8; 32] = hex::decode(row_hash).unwrap().try_into().unwrap();
            acc.push_leaf(leaf_hash(&hex::encode(raw)).unwrap());
        }
        assert_eq!(acc.root_hex(), merkle_root(&leaves).unwrap().to_hex());
    }

    #[test]
    fn empty_accumulator_root_is_sha256_of_empty() {
        assert_eq!(
            MerkleAccumulator::new().root_hex(),
            hex::encode(sha256(b""))
        );
    }
}
