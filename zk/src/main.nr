// SPDX-License-Identifier: MIT
// Zero-Knowledge Anonymous Claim Circuit for dshap VerifiableDataEscrow
//
// Public inputs (verified on-chain by Solidity verifier):
//   merkle_root   - Dataset Merkle root committed in VerifiableDataEscrow
//   dataset_id    - Dataset identifier (bytes32 as Field)
//   nullifier_hash - Poseidon(contributor_secret, dataset_id) - prevents double claiming
//   recipient      - Recipient address (uint160 as Field)
//   shapley_bps    - Shapley basis points (0-10000)
//
// Private witness (never leaves contributor's machine):
//   contributor_secret - Random secret known only to contributor
//   path_indices       - Merkle path direction bits (0=left, 1=right)
//   siblings           - Merkle path sibling hashes

use dep::std::hash::poseidon;

// Maximum tree depth: 2^20 = 1,048,576 contributors per dataset
global TREE_DEPTH: u32 = 20;

fn main(
    // === Public inputs (constrained on-chain) ===
    merkle_root: pub Field,
    dataset_id: pub Field,
    nullifier_hash: pub Field,
    recipient: pub Field,
    shapley_bps: pub Field,

    // === Private witness (off-chain only) ===
    contributor_secret: Field,
    path_indices: [u1; TREE_DEPTH],
    siblings: [Field; TREE_DEPTH],
) {
    // 1. Verify deterministic nullifier = Poseidon(secret, dataset_id)
    //    Prevents anonymous double-claiming without revealing identity.
    let computed_nullifier = poseidon::bn254::hash_2([contributor_secret, dataset_id]);
    assert(computed_nullifier == nullifier_hash);

    // 2. Reconstruct leaf commitment: Poseidon(secret, dataset_id, shapley_bps)
    let mut current = poseidon::bn254::hash_3([
        contributor_secret,
        dataset_id,
        shapley_bps,
    ]);

    // 3. Verify Merkle inclusion path up to the root
    for i in 0..TREE_DEPTH {
        let sibling = siblings[i];
        let (left, right) = if path_indices[i] == 0 {
            (current, sibling)
        } else {
            (sibling, current)
        };
        current = poseidon::bn254::hash_2([left, right]);
    }

    // 4. Merkle root must match the committed root
    assert(current == merkle_root);

    // 5. Bind recipient to the proof to prevent MEV front-running
    //    The proof is only valid for this specific recipient address.
    let _recipient_binding = recipient * recipient;
}
