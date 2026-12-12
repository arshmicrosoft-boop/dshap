//! `dshap-stylus` — Arbitrum Stylus WASM verification primitives.
//!
//! Pure-Rust primitives that are expensive or impractical in Solidity:
//!
//! * [`verify_rfc6962_proof`] — SHA-256 RFC 6962 inclusion proofs (dataset roots).
//! * [`keccak_merkle::verify_oz_proof`] — OpenZeppelin sorted-pair Keccak proofs
//!   (the escrow's `payoutRoot`), byte-compatible with `MerkleProof.verify`.
//! * [`apportion_hamilton_bps`] — largest-remainder apportionment to exactly
//!   10 000 bps.
//! * [`poseidon`] — BN254 `x^5` Poseidon hashing plus a Poseidon Merkle
//!   verifier, for anonymous-claim and derivation circuits.
//! * [`spotcheck`] — optimistic fraud proof for an individual KNN-Shapley
//!   contribution.
//!
//! The core logic is dependency-light (`sha2`, `sha3`) so it compiles and tests
//! natively without a WASM toolchain. Feature-gate `stylus-sdk` exposes
//! `#[external]` entrypoints callable from Solidity callers on Arbitrum Stylus;
//! `light-poseidon` / `ark-*` appear only as `dev`-dependencies and never enter
//! the deployed artifact.

// `stylus-proc` expands `#[entrypoint]` and `#[external]` into items that name
// `alloc::vec::Vec`, and `alloc` is not in the extern prelude unless it is
// declared. Without this, the wasm32 type-check fails with E0432/E0433
// ("unresolved import `alloc`") on every entrypoint -- the compiler's own
// suggestion is to add exactly this line.
extern crate alloc;

use sha2::{Digest, Sha256};

pub mod fr;
pub mod keccak_merkle;
pub mod poseidon;
pub mod poseidon_consts;
pub mod spotcheck;
pub mod word;

pub use keccak_merkle::{compute_oz_leaf_hash, verify_oz_proof};
pub use poseidon::{hash2_bytes, merkle_verify as poseidon_merkle_verify};
pub use spotcheck::{
    verify_single_contribution, verify_single_contribution_words, SpotCheckError, SpotCheckParams,
};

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
        let is_left = idx.is_multiple_of(2);
        let sibling_index = if is_left { idx + 1 } else { idx - 1 };

        // RFC 6962 promotes odd nodes: if the sibling index is out of range,
        // the current node is promoted unchanged to the next level.
        if sibling_index >= count {
            idx /= 2;
            count = count.div_ceil(2);
            continue;
        }

        let (left, right) = if is_left {
            (computed, sibling)
        } else {
            (sibling, computed)
        };
        computed = hash_node(&left, &right);

        idx /= 2;
        count = count.div_ceil(2);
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
    //! Stylus entrypoints.
    //!
    //! This module is deliberately the thinnest possible shell. Every method
    //! converts ABI words (or `U256` scalars) into plain `[u8; 32]` /
    //! `[u8; 20]` values and calls into the native modules, which are compiled
    //! and tested on the host. Nothing here re-implements verification logic, so
    //! the tested code and the deployed code are the same code.
    //!
    //! Two deliberate ABI choices:
    //!
    //! * Every method takes `&self`, so `stylus-proc` marks it `view` and a
    //!   Solidity caller emits `STATICCALL`. A verifier that cannot reenter or
    //!   mutate state is far easier to justify inside a payout path.
    //! * Integers are accepted as `U256` and narrowed through
    //!   [`crate::word`], which **rejects** values that do not fit rather than
    //!   truncating them. The spot-check entrypoint reports that as
    //!   [`SpotCheckError::WordTooWide`] (code 8); the boolean verifiers report
    //!   `false`, which is the only failure they can express.
    //!
    //! Build with `cargo stylus build`, or `cargo build --target
    //! wasm32-unknown-unknown --features stylus-sdk` for a wasm-only check. The
    //! host `cargo test` suite cannot compile this module (it needs
    //! `target_arch = "wasm32"`), which is exactly why the logic lives outside
    //! it.

    use stylus_sdk::{
        alloy_primitives::{Address, B256, U256},
        prelude::*,
    };

    use super::*;
    use crate::spotcheck::SpotCheckError;
    use crate::word::{u64_from_word, u128_from_word};

    sol_storage! {
        #[entrypoint]
        pub struct DshapStylus {
            bool initialized;
        }
    }

    /// Collect fixed-width words from a `B256[]` argument.
    fn words_from(nodes: &[B256]) -> Vec<[u8; 32]> {
        nodes.iter().map(|n| n.0).collect()
    }

    #[external]
    impl DshapStylus {
        /// Verify an RFC 6962 SHA-256 Merkle inclusion proof.
        pub fn verify_rfc6962_proof(
            &self,
            root: B256,
            leaf: B256,
            index: U256,
            total_leaves: U256,
            proof_nodes: Vec<B256>,
        ) -> bool {
            // Narrow through the same checked decoder the spot-check uses, so a
            // wide `index` is rejected instead of wrapping to a valid one.
            let index_word = index.to_be_bytes::<32>();
            let total_word = total_leaves.to_be_bytes::<32>();
            let (Some(idx), Some(total)) =
                (u64_from_word(&index_word), u64_from_word(&total_word))
            else {
                return false;
            };
            super::verify_rfc6962_proof(&root.0, &leaf.0, idx, total, &words_from(&proof_nodes))
        }

        /// Verify an OpenZeppelin sorted-pair Keccak proof (the escrow's
        /// `payoutRoot`). Byte-identical to `MerkleProof.verify`.
        pub fn verify_oz_proof(&self, root: B256, leaf: B256, proof_nodes: Vec<B256>) -> bool {
            super::verify_oz_proof(&root.0, &leaf.0, &words_from(&proof_nodes))
        }

        /// Compute the double-hashed escrow leaf for `(index, account, bps)`.
        ///
        /// Returns the zero word when `index` or `bps` does not fit in `u64`.
        /// `bps` is bounded by `TOTAL_BPS` in the escrow, so the useful domain is
        /// far inside `u64`.
        pub fn compute_oz_leaf_hash(&self, index: U256, account: Address, bps: U256) -> B256 {
            let index_word = index.to_be_bytes::<32>();
            let bps_word = bps.to_be_bytes::<32>();
            let (Some(idx), Some(bps)) = (u64_from_word(&index_word), u64_from_word(&bps_word))
            else {
                return B256::ZERO;
            };
            // `Address` is `FixedBytes<20>`; pass the array itself rather than
            // `as_slice()`, which yields `&[u8]` and does not match the
            // `&[u8; 20]` parameter. Only the wasm32 build compiles this block,
            // which is why the mismatch surfaced there and nowhere else.
            B256::from(super::compute_oz_leaf_hash(idx, &account.0, bps))
        }

        /// Hamilton largest-remainder apportionment to exactly `target_bps`.
        ///
        /// Returns an empty vector if any input does not fit in `u128`; callers
        /// must treat a length mismatch as a rejection.
        pub fn apportion_hamilton_bps(&self, scores: Vec<U256>, target_bps: U256) -> Vec<U256> {
            let target_word = target_bps.to_be_bytes::<32>();
            let Some(target) = u128_from_word(&target_word) else {
                return Vec::new();
            };
            let mut input = Vec::with_capacity(scores.len());
            for s in &scores {
                let word = s.to_be_bytes::<32>();
                match u128_from_word(&word) {
                    Some(v) => input.push(v),
                    None => return Vec::new(),
                }
            }
            super::apportion_hamilton_bps(&input, target)
                .into_iter()
                .map(U256::from)
                .collect()
        }

        /// Poseidon over BN254 Fr, two inputs at state width 3.
        ///
        /// Returns the zero word for a non-canonical input (`>= p`) instead of
        /// failing, because `B256` has no error channel. Use
        /// [`Self::poseidon_merkle_verify`] when a rejection must be explicit.
        pub fn poseidon2_hash(&self, a: B256, b: B256) -> B256 {
            B256::from(super::hash2_bytes(&a.0, &b.0).unwrap_or([0u8; 32]))
        }

        /// Verify a Poseidon Merkle inclusion proof.
        ///
        /// Returns `false` for non-canonical encodings or an `index` outside the
        /// tree depth, so a proof cannot be replayed at a different position.
        pub fn poseidon_merkle_verify(
            &self,
            root: B256,
            leaf: B256,
            index: U256,
            proof_nodes: Vec<B256>,
        ) -> bool {
            let index_word = index.to_be_bytes::<32>();
            let Some(idx) = u64_from_word(&index_word) else {
                return false;
            };
            super::poseidon_merkle_verify(&root.0, &leaf.0, idx, &words_from(&proof_nodes))
        }

        /// Optimistic fraud proof for one contiguous window of the KNN-Shapley
        /// backward recurrence.
        ///
        /// Returns `0` when the window is consistent, otherwise a
        /// [`SpotCheckError`] code. A `uint256` argument that does not fit the
        /// narrower integer width yields code 8.
        pub fn verify_single_contribution(
            &self,
            n: U256,
            k: U256,
            scale: U256,
            tolerance: U256,
            ranks: Vec<U256>,
            utilities: Vec<U256>,
            s_claim: Vec<U256>,
        ) -> u8 {
            let n_word = n.to_be_bytes::<32>();
            let k_word = k.to_be_bytes::<32>();
            let scale_word = scale.to_be_bytes::<32>();
            let tolerance_word = tolerance.to_be_bytes::<32>();

            let (Some(n), Some(k), Some(scale), Some(tolerance)) = (
                u64_from_word(&n_word),
                u64_from_word(&k_word),
                u128_from_word(&scale_word),
                u128_from_word(&tolerance_word),
            ) else {
                return SpotCheckError::WordTooWide.code();
            };

            let to_words = |values: &[U256]| -> Vec<[u8; 32]> {
                values.iter().map(|v| v.to_be_bytes::<32>()).collect()
            };

            super::spotcheck::verify_single_contribution_words(
                &SpotCheckParams {
                    n,
                    k,
                    scale,
                    tolerance,
                },
                &to_words(&ranks),
                &to_words(&utilities),
                &to_words(&s_claim),
            )
        }
    }
}
