//! `dshap-stylus` — Arbitrum Stylus WASM verification primitives.
//!
//! Pure-Rust RFC 6962 SHA-256 Merkle proof verification and Hamilton
//! largest-remainder apportionment, compiled to WASM for Arbitrum Stylus.
//!
//! The core logic is dependency-light (`sha2` only) so it compiles and tests
//! natively without a WASM toolchain. Feature-gate `stylus-sdk` exposes
//! `#[external]` entrypoints callable from Solidity callers on Arbitrum Stylus.

use sha2::{Digest, Sha256};

/// RFC 6962 domain separation prefixes.
const LEAF_PREFIX: u8 = 0x00;
const NODE_PREFIX: u8 = 0x01;

/// Verify an RFC 6962 SHA-256 Merkle inclusion proof.
///
/// # Arguments
/// * `root`          — expected root hash
/// * `leaf`          — leaf hash to prove (already domain-separated by caller)
/// * `index`         — leaf index in the tree
/// * `total_leaves`  — total number of leaves
/// * `proof_nodes`   — sibling hashes from leaf to root
///
/// Returns `true` if the proof is valid.
pub fn verify_rfc6962_proof(
    root: &[u8; 32],
    leaf: &[u8; 32],
    index: u64,
    total_leaves: u64,
    proof_nodes: &[[u8; 32]],
) -> bool {
    let mut computed = hash_leaf(leaf);

    let mut idx = index;
    let mut count = total_leaves;

    for &sibling in proof_nodes.iter() {
        let is_left = idx % 2 == 0;
        let sibling_index = if is_left { idx + 1 } else { idx - 1 };

        // RFC 6962 promotes odd nodes: if the sibling index is out of range,
        // the current node is promoted unchanged to the next level.
        if sibling_index >= count {
            idx /= 2;
            count = (count + 1) / 2;
            continue;
        }

        let (left, right) = if is_left {
            (computed, sibling)
        } else {
            (sibling, computed)
        };
        computed = hash_node(&left, &right);

        idx /= 2;
        count = (count + 1) / 2;
    }

    &computed == root
}

/// Hash a single RFC 6962 leaf: `SHA256(0x00 || data)`.
fn hash_leaf(data: &[u8; 32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update([LEAF_PREFIX]);
    hasher.update(data);
    hasher.finalize().into()
}

/// Hash an RFC 6962 internal node: `SHA256(0x01 || left || right)`.
fn hash_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update([NODE_PREFIX]);
    hasher.update(left);
    hasher.update(right);
    hasher.finalize().into()
}

/// Hamilton largest-remainder apportionment to exactly `target_bps`.
///
/// Returns per-contributor basis points summing to exactly `target_bps`.
pub fn apportion_hamilton_bps(scores: &[u128], target_bps: u128) -> Vec<u128> {
    let total: u128 = scores.iter().sum();
    if total == 0 || scores.is_empty() {
        return vec![0u128; scores.len()];
    }

    let mut raw: Vec<(u128, u128, usize)> = scores
        .iter()
        .enumerate()
        .map(|(i, &s)| {
            let raw_bps = s * target_bps / total;
            let remainder = (s * target_bps) % total;
            (raw_bps, remainder, i)
        })
        .collect();

    let sum: u128 = raw.iter().map(|(r, _, _)| r).sum();
    let dust = target_bps.saturating_sub(sum);

    raw.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(&b.2)));

    let mut result = vec![0u128; scores.len()];
    for (raw_bps, _, idx) in &raw {
        result[*idx] = *raw_bps;
    }

    let dust_alloc = dust.min(raw.len() as u128);
    for &(_, _, original_idx) in raw.iter().take(dust_alloc as usize) {
        result[original_idx] += 1;
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build an RFC 6962 tree bottom-up and return the root.
    /// Leaves are domain-separated with `hash_leaf` before internal hashing.
    fn build_rfc6962_root(leaves: &[[u8; 32]]) -> [u8; 32] {
        let mut level: Vec<[u8; 32]> = leaves.iter().map(hash_leaf).collect();
        while level.len() > 1 {
            let mut next = Vec::new();
            for chunk in level.chunks(2) {
                if chunk.len() == 2 {
                    next.push(hash_node(&chunk[0], &chunk[1]));
                } else {
                    // Odd node: promote unchanged
                    next.push(chunk[0]);
                }
            }
            level = next;
        }
        level[0]
    }

    /// Build proof nodes for leaf at `index`.
    /// Leaves are domain-separated; proof nodes are internal node hashes.
    fn build_rfc6962_proof(leaves: &[[u8; 32]], index: usize) -> Vec<[u8; 32]> {
        let mut level: Vec<[u8; 32]> = leaves.iter().map(hash_leaf).collect();
        let mut idx = index;
        let mut proof = Vec::new();

        while level.len() > 1 {
            let mut next = Vec::new();
            for i in (0..level.len()).step_by(2) {
                if i + 1 < level.len() {
                    let (left, right) = (level[i], level[i + 1]);
                    if i == idx || i + 1 == idx {
                        // This pair contains our target; push the sibling
                        proof.push(if i == idx { right } else { left });
                    }
                    next.push(hash_node(&left, &right));
                } else {
                    // Odd node promoted
                    next.push(level[i]);
                }
            }
            idx /= 2;
            level = next;
        }

        proof
    }

    #[test]
    fn verify_rfc6962_roundtrip_single_leaf() {
        let leaf = [42u8; 32];
        let root = hash_leaf(&leaf);
        assert!(verify_rfc6962_proof(&root, &leaf, 0, 1, &[]));
    }

    #[test]
    fn verify_rfc6962_roundtrip_multi_leaf() {
        let leaves: Vec<[u8; 32]> = (0..8)
            .map(|i| [i as u8; 32])
            .collect();
        let root = build_rfc6962_root(&leaves);

        for i in 0..leaves.len() {
            let proof = build_rfc6962_proof(&leaves, i);
            assert!(
                verify_rfc6962_proof(&root, &leaves[i], i as u64, leaves.len() as u64, &proof),
                "proof for leaf {i} failed"
            );
        }
    }

    #[test]
    fn verify_rfc6962_rejects_wrong_leaf() {
        let leaves: Vec<[u8; 32]> = (0..4).map(|i| [i as u8; 32]).collect();
        let root = build_rfc6962_root(&leaves);
        let proof = build_rfc6962_proof(&leaves, 0);

        // A valid proof for leaf 0 must NOT verify leaf 1
        assert!(!verify_rfc6962_proof(
            &root,
            &leaves[1],
            0,
            leaves.len() as u64,
            &proof
        ));
    }

    #[test]
    fn apportion_hamilton_sums_to_target() {
        let scores = vec![100u128, 300, 600];
        let result = apportion_hamilton_bps(&scores, 10_000);
        let total: u128 = result.iter().sum();
        assert_eq!(total, 10_000);
        // 10%, 30%, 60% -> 1000, 3000, 6000
        assert_eq!(result, vec![1000, 3000, 6000]);
    }

    #[test]
    fn apportion_hamilton_dust_distribution() {
        // 3 scores of 1 each: total=3, target=10000
        // raw_bps = 3333 each, sum=9999, dust=1 -> goes to index 0 (tie broken by index)
        let scores = vec![1u128, 1, 1];
        let result = apportion_hamilton_bps(&scores, 10_000);
        let total: u128 = result.iter().sum();
        assert_eq!(total, 10_000);
        assert_eq!(result, vec![3334, 3333, 3333]);
    }

    #[test]
    fn apportion_hamilton_zero_scores() {
        let scores = vec![0u128, 0, 0];
        let result = apportion_hamilton_bps(&scores, 10_000);
        assert_eq!(result, vec![0, 0, 0]);
    }
}

#[cfg(all(feature = "stylus-sdk", target_arch = "wasm32"))]
mod stylus {
    use stylus_sdk::{alloy_primitives::U256, prelude::*};
    use super::*;

    sol_storage! {
        #[entrypoint]
        pub struct DshapStylus {
            bool initialized;
        }
    }

    #[external]
    impl DshapStylus {
        /// Verify an RFC 6962 SHA-256 Merkle inclusion proof on-chain.
        pub fn verify_rfc6962_proof(
            &mut self,
            root: [u8; 32],
            leaf: [u8; 32],
            index: U256,
            total_leaves: U256,
            proof_nodes: Vec<[u8; 32]>,
        ) -> bool {
            let index_u64: u64 = index.try_into().unwrap_or(u64::MAX);
            let total_u64: u64 = total_leaves.try_into().unwrap_or(u64::MAX);
            super::verify_rfc6962_proof(&root, &leaf, index_u64, total_u64, &proof_nodes)
        }

        /// Run Hamilton largest-remainder apportionment on-chain.
        pub fn apportion_hamilton_bps(
            &mut self,
            scores: Vec<u128>,
            target_bps: u128,
        ) -> Vec<u128> {
            super::apportion_hamilton_bps(&scores, target_bps)
        }
    }
}
