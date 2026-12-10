// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {IStylusVerifier} from "../../src/IStylusVerifier.sol";

/**
 * @title MockStylusVerifier
 * @notice Solidity stand-in for the deployed Stylus program, used to test the
 *         escrow's interop path without an Arbitrum node.
 *
 * @dev This is **not** a benchmark baseline. It exists so the escrow's
 *      try-Stylus-first/fallback logic can be exercised in a Foundry test, and
 *      so the honest path can be proven to agree with `MerkleProof.verify`.
 *      Gas measured against this contract says nothing about Stylus: a real
 *      comparison needs the WASM program on-chain. `BENCHMARKS.md` says so
 *      explicitly.
 *
 *      The mode is settable so tests can simulate each outcome a real verifier
 *      could produce: agreement, disagreement, revert, and an unconditional
 *      `true` (which is the trust hazard, not a supported configuration).
 */
contract MockStylusVerifier is IStylusVerifier {
    enum Mode {
        /// Behave exactly like `MerkleProof.verify`.
        Honest,
        /// Revert on every call (out of ink, missing program, …).
        AlwaysRevert,
        /// Return false without reverting.
        AlwaysFalse,
        /// Return true without checking anything.
        AlwaysTrue
    }

    Mode public mode;

    error StylusOutOfInk();

    constructor(Mode _mode) {
        mode = _mode;
    }

    function setMode(Mode _mode) external {
        mode = _mode;
    }

    // --- IStylusVerifier ----------------------------------------------------

    function verify_oz_proof(
        bytes32 root,
        bytes32 leaf,
        bytes32[] calldata proof
    ) external view returns (bool) {
        Mode m = mode;
        if (m == Mode.AlwaysRevert) revert StylusOutOfInk();
        if (m == Mode.AlwaysFalse) return false;
        if (m == Mode.AlwaysTrue) return true;

        bytes32 computed = leaf;
        for (uint256 i = 0; i < proof.length; i++) {
            computed = _hashPair(computed, proof[i]);
        }
        return computed == root;
    }

    function compute_oz_leaf_hash(
        uint256 index,
        address account,
        uint256 bps
    ) external pure returns (bytes32) {
        return keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))));
    }

    function verify_rfc6962_proof(
        bytes32,
        bytes32,
        uint256,
        uint256,
        bytes32[] calldata
    ) external pure returns (bool) {
        revert("MockStylusVerifier: rfc6962 not mocked");
    }

    function apportion_hamilton_bps(
        uint256[] calldata,
        uint256
    ) external pure returns (uint256[] memory) {
        revert("MockStylusVerifier: apportion not mocked");
    }

    function poseidon2_hash(bytes32, bytes32) external pure returns (bytes32) {
        revert("MockStylusVerifier: poseidon not mocked");
    }

    function poseidon_merkle_verify(
        bytes32,
        bytes32,
        uint256,
        bytes32[] calldata
    ) external pure returns (bool) {
        revert("MockStylusVerifier: poseidon merkle not mocked");
    }

    function verify_single_contribution(
        uint256,
        uint256,
        uint256,
        uint256,
        uint256[] calldata,
        uint256[] calldata,
        uint256[] calldata
    ) external pure returns (uint8) {
        revert("MockStylusVerifier: spot-check not mocked");
    }

    // --- helpers ------------------------------------------------------------

    function _hashPair(bytes32 a, bytes32 b) private pure returns (bytes32) {
        return a < b ? keccak256(abi.encodePacked(a, b)) : keccak256(abi.encodePacked(b, a));
    }
}
