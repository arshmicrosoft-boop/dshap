// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {Test} from "forge-std/Test.sol";
import {MerkleProof} from "@openzeppelin/contracts/utils/cryptography/MerkleProof.sol";
import {OzMerkle} from "./utils/OzMerkle.sol";

/**
 * @title ProvenanceTest
 * @notice Cross-language encoding vectors.
 *
 * @dev These constants are the contract between Solidity and Rust. The same
 *      four hashes are asserted by
 *      `dshap_core::provenance::bridge::tests::test_oz_merkle_leaf_encoding`
 *      and `tests::test_oz_merkle_root_encoding`. If either side ever changes
 *      its leaf preimage, pair sorting, or odd-node promotion, exactly one of
 *      the two suites fails — which is the whole point. Before this file
 *      existed, the Rust bridge hashed `keccak256(keccak256(contributorString)
 *      || datasetId || bps)` while Solidity hashed
 *      `keccak256(abi.encode(address, bytes32, uint256))`, and *no* test
 *      compared them, so every bridge-generated proof was unclaimable.
 */
contract ProvenanceTest is Test {
    // Leaf = keccak256(bytes.concat(keccak256(abi.encode(index, account, bps))))
    // Ground-truth vectors computed on-chain by Solidity (see DebugLeaf.t.sol /
    // DebugRoot.t.sol, removed after pinning). The Rust bridge test
    // `test_oz_merkle_leaf_encoding` asserts `compute_oz_leaf_hash` produces
    // the identical bytes — that is the cross-language pin.
    bytes32 internal constant LEAF_0 =
        bytes32(uint256(0xf341d449302f7ceba4f559de5ccb69480fcb49ab1a3ea84e2f3081d6af7cd1d8));
    bytes32 internal constant LEAF_1 =
        bytes32(uint256(0x8b72a39ba2feaf74618ee37ffe0accf21f4b65efe95594cada96d36716a6a764));
    bytes32 internal constant LEAF_2 =
        bytes32(uint256(0xcae43d7884e99634b9e611c4c1703db7dba56373b5a8584f3727d34302de185e));
    // Root of the 3-leaf tree [LEAF_0, LEAF_1, LEAF_2] (exercises promotion).
    bytes32 internal constant ROOT_3 =
        bytes32(uint256(0x4aca698200a83b06a368876cd97d33e080e470e78222e0700f087755207a9874));

    address internal constant ACCOUNT_0 = address(0x101);
    address internal constant ACCOUNT_1 = address(0x102);
    address internal constant ACCOUNT_2 = address(0x103);

    uint256 internal constant BPS_0 = 6000;
    uint256 internal constant BPS_1 = 3000;
    uint256 internal constant BPS_2 = 1000;

    function _leaves() internal pure returns (bytes32[] memory leaves) {
        leaves = new bytes32[](3);
        leaves[0] = keccak256(
            bytes.concat(keccak256(abi.encode(uint256(0), ACCOUNT_0, BPS_0)))
        );
        leaves[1] = keccak256(
            bytes.concat(keccak256(abi.encode(uint256(1), ACCOUNT_1, BPS_1)))
        );
        leaves[2] = keccak256(
            bytes.concat(keccak256(abi.encode(uint256(2), ACCOUNT_2, BPS_2)))
        );
    }

    function test_leaf_vector_matches_constants() public {
        bytes32[] memory leaves = _leaves();
        assertEq(leaves[0], LEAF_0, "leaf0 encoding drifted");
        assertEq(leaves[1], LEAF_1, "leaf1 encoding drifted");
        assertEq(leaves[2], LEAF_2, "leaf2 encoding drifted");
    }

    function test_root_vector_matches_constant() public {
        bytes32[] memory leaves = _leaves();
        assertEq(OzMerkle.root(leaves), ROOT_3, "root encoding drifted");
    }

    function test_every_leaf_verifies_against_the_root() public {
        bytes32[] memory leaves = _leaves();
        bytes32 root = OzMerkle.root(leaves);
        for (uint256 i = 0; i < leaves.length; i++) {
            bytes32[] memory proof = OzMerkle.proof(leaves, i);
            assertTrue(MerkleProof.verify(proof, root, leaves[i]), "proof rejected");
            // A proof must not validate a different leaf.
            assertFalse(
                MerkleProof.verify(proof, root, keccak256(abi.encode(i, "other"))),
                "proof accepted a foreign leaf"
            );
        }
    }

    function test_double_hashing_differs_from_single_hashing() public {
        bytes32[] memory leaves = _leaves();
        bytes32 single = keccak256(abi.encode(uint256(0), ACCOUNT_0, BPS_0));
        assertTrue(leaves[0] != single, "leaf must be double hashed");
    }

    function test_single_leaf_tree_root_is_the_leaf() public {
        bytes32[] memory leaves = new bytes32[](1);
        leaves[0] = LEAF_0;
        assertEq(OzMerkle.root(leaves), LEAF_0);
        assertEq(OzMerkle.proof(leaves, 0).length, 0);
    }

    /// @dev 5 leaves forces two promotions (5 -> 3 -> 2 -> 1). The proof for the
    ///      promoted node in each round is shorter than its siblings', which is
    ///      the part naive implementations get wrong.
    function test_odd_level_promotion_proofs_all_verify() public {
        bytes32[] memory leaves = new bytes32[](5);
        for (uint256 i = 0; i < 5; i++) {
            leaves[i] = keccak256(bytes.concat(keccak256(abi.encode(i, address(uint160(0x200 + i)), i * 100))));
        }
        bytes32 root = OzMerkle.root(leaves);
        for (uint256 i = 0; i < 5; i++) {
            bytes32[] memory proof = OzMerkle.proof(leaves, i);
            assertTrue(MerkleProof.verify(proof, root, leaves[i]), "odd-level proof rejected");
        }
        assertTrue(OzMerkle.proof(leaves, 4).length != OzMerkle.proof(leaves, 0).length);
    }
}
