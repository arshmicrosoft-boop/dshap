// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

/**
 * @title IStylusVerifier
 * @notice Verification primitives that are expensive on the EVM but cheap as
 *         native 64-bit code on Arbitrum Stylus.
 *
 * ## What this interface is *not*
 *
 * It is not a separate proof system. `verify_oz_proof` must return exactly what
 * OpenZeppelin's `MerkleProof.verify` returns for the same inputs, and
 * `compute_oz_leaf_hash` must return exactly what
 * `VerifiableDataEscrow.computeLeaf` returns. The Rust side is pinned to the
 * Solidity side by unit tests on both ends (a fixed `cast keccak` vector on the
 * Rust side, and a test in `VerifiableDataEscrow.t.sol` asserting that the
 * Stylus leaf equals the Solidity leaf).
 *
 * ## Mutability
 *
 * Every function is declared `view`. Stylus exposes these entrypoints taking
 * `&self`, which the SDK marks `view`, so a caller emits `STATICCALL`. A
 * verifier that cannot reenter or mutate state is far easier to accept inside a
 * payout path — and a `staticcall` to a non-view contract reverts, so the
 * guarantee is enforced by the EVM rather than by convention.
 *
 * ## Address type
 *
 * `address` (not `bytes20` or a left-padded word) so that the ABI encoder
 * produces the canonical `address` type. The Rust side decodes it as
 * `alloy_primitives::Address`, which is a right-aligned 20-byte value; both
 * agree on the wire layout.
 */
interface IStylusVerifier {
    /**
     * @notice Verify an OpenZeppelin sorted-pair Keccak Merkle inclusion proof.
     * @param root  Committed root (`VerifiableDataEscrow.payoutRoot`).
     * @param leaf  Double-hashed leaf, see {compute_oz_leaf_hash}.
     * @param proof Sibling hashes from leaf to root.
     * @return      True iff folding `leaf` through `proof` reproduces `root`.
     *
     * @dev Sorted-pair hashing makes the path order-independent, so no index is
     *      needed. This must match `MerkleProof.verify` byte for byte.
     */
    function verify_oz_proof(
        bytes32 root,
        bytes32 leaf,
        bytes32[] calldata proof
    ) external view returns (bool);

    /**
     * @notice Double-hashed OpenZeppelin leaf for `(index, account, bps)`.
     * @return `keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))`
     *
     * @dev Must equal `VerifiableDataEscrow.computeLeaf`. Returns `bytes32(0)`
     *      when `bps` does not fit the implementation's width; `bps` is bounded
     *      by 10 000 in the escrow, so the useful domain is far inside it.
     */
    function compute_oz_leaf_hash(
        uint256 index,
        address account,
        uint256 bps
    ) external view returns (bytes32);

    /**
     * @notice RFC 6962 (tree-headers) SHA-256 inclusion proof.
     * @param root         Expected root.
     * @param leaf         Leaf hash, already domain separated by the caller.
     * @param index        Leaf index inside the tree.
     * @param totalLeaves  Total leaf count; determines odd-node promotion.
     * @param proof        Sibling hashes from leaf to root.
     *
     * @dev Used for dataset roots, where the tree is deep (log2 of the row
     *      count) and each level costs a SHA-256 compression. `index` and
     *      `totalLeaves` are `uint256` in the ABI; the Rust side rejects values
     *      that do not fit in `uint64` rather than truncating them.
     */
    function verify_rfc6962_proof(
        bytes32 root,
        bytes32 leaf,
        uint256 index,
        uint256 totalLeaves,
        bytes32[] calldata proof
    ) external view returns (bool);

    /**
     * @notice Largest-remainder apportionment of `targetBps` over `scores`.
     * @dev Returns one share per score, summing to exactly `targetBps`. Returns
     *      an empty array if any input does not fit the implementation's width;
     *      callers must check the length.
     */
    function apportion_hamilton_bps(
        uint256[] calldata scores,
        uint256 targetBps
    ) external view returns (uint256[] memory);

    /**
     * @notice BN254 Poseidon hash of two field elements (`x^5` S-box, t = 3).
     * @dev Inputs and output are canonical 32-byte big-endian field encodings.
     *      Returns `bytes32(0)` for a non-canonical input (`>= p`), because the
     *      return type has no error channel; use {poseidon_merkle_verify} when a
     *      rejection must be explicit.
     */
    function poseidon2_hash(
        bytes32 a,
        bytes32 b
    ) external view returns (bytes32);

    /**
     * @notice BN254 Poseidon Merkle inclusion proof.
     * @dev Returns false for a non-canonical encoding anywhere in the path, or
     *      when `index >= 2^proof.length`, so a proof cannot be replayed at a
     *      different leaf position.
     */
    function poseidon_merkle_verify(
        bytes32 root,
        bytes32 leaf,
        uint256 index,
        bytes32[] calldata proof
    ) external view returns (bool);

    /**
     * @notice Optimistic fraud proof for one contiguous window of the
     *         KNN-Shapley backward recurrence.
     * @return code 0 when the window is consistent, otherwise a stable error
     *         code (1 bad parameters, 2 length mismatch, 3 non-contiguous ranks,
     *         4 rank out of range, 5 value out of range, 6 recurrence violated,
     *         7 terminal violated, 8 ABI word too wide).
     *
     * @dev This checks *local* consistency of the supplied window only. See
     *      `crates/dshap-stylus/src/spotcheck.rs` for the documented trust
     *      boundary: a self-consistent fabricated window is not detected here.
     */
    function verify_single_contribution(
        uint256 n,
        uint256 k,
        uint256 scale,
        uint256 tolerance,
        uint256[] calldata ranks,
        uint256[] calldata utilities,
        uint256[] calldata sClaim
    ) external view returns (uint8 code);
}
