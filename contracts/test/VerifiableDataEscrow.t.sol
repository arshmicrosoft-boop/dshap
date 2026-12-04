// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "forge-std/Test.sol";
import "@openzeppelin/contracts/token/ERC20/MockERC20.sol";
import "../src/VerifiableDataEscrow.sol";

contract VerifiableDataEscrowTest is Test {
    MockERC20 public token;
    VerifiableDataEscrow public escrow;

    address owner = address(0x1234);
    address contributorA = address(0x5678);
    address contributorB = address(0x9abc);

    bytes32 datasetId = keccak256("dataset-1");
    uint256 totalPool = 1_000_000 * 10**18;
    uint256 totalShapleyBps = 10_000;

    // Leaves for two contributors:
    // A: 6000 bps, B: 4000 bps
    bytes32 leafA;
    bytes32 leafB;
    bytes32[] public proofA;
    bytes32[] public proofB;

    function setUp() public {
        token = new MockERC20("Test Token", "TST", 18);
        token.mint(owner, totalPool);

        // Build a 2-leaf Merkle tree
        leafA = keccak256(abi.encode(contributorA, datasetId, 6000));
        leafB = keccak256(abi.encode(contributorB, datasetId, 4000));
        bytes32 root = MerkleTree.computeRoot([leafA, leafB]);

        proofA = MerkleTree.getProof([leafA, leafB], leafA);
        proofB = MerkleTree.getProof([leafA, leafB], leafB);

        escrow = new VerifiableDataEscrow(
            root,
            datasetId,
            address(token),
            totalPool,
            totalShapleyBps
        );

        // Deposit the full pool
        vm.prank(owner);
        token.approve(address(escrow), totalPool);
        escrow.deposit(totalPool);
    }

    function test_contributorA_claims_proportionally() public {
        uint256 before = token.balanceOf(contributorA);

        vm.prank(contributorA);
        escrow.claim(proofA, contributorA, datasetId, 6000);

        uint256 expected = (totalPool * 6000) / totalShapleyBps;
        assertEq(token.balanceOf(contributorA) - before, expected);
        assertTrue(escrow.hasClaimed(contributorA));
    }

    function test_contributorB_claims_proportionally() public {
        uint256 before = token.balanceOf(contributorB);

        vm.prank(contributorB);
        escrow.claim(proofB, contributorB, datasetId, 4000);

        uint256 expected = (totalPool * 4000) / totalShapleyBps;
        assertEq(token.balanceOf(contributorB) - before, expected);
        assertTrue(escrow.hasClaimed(contributorB));
    }

    function test_double_claim_rejected() public {
        vm.prank(contributorA);
        escrow.claim(proofA, contributorA, datasetId, 6000);

        vm.expectRevert("already claimed");
        vm.prank(contributorA);
        escrow.claim(proofA, contributorA, datasetId, 6000);
    }

    function test_invalid_proof_rejected() public {
        // Use B's proof to claim for A - should fail
        vm.expectRevert("invalid merkle proof");
        vm.prank(contributorA);
        escrow.claim(proofB, contributorA, datasetId, 6000);
    }

    function test_wrong_dataset_id_rejected() public {
        vm.expectRevert("dataset id mismatch");
        vm.prank(contributorA);
        escrow.claim(proofA, contributorA, keccak256("other-dataset"), 6000);
    }

    function test_zero_shapley_rejected() public {
        vm.expectRevert("shapley bps must be positive");
        vm.prank(contributorA);
        escrow.claim(proofA, contributorA, datasetId, 0);
    }

    // Merkle tree helper (minimal implementation for testing)
    library MerkleTree {
        function computeRoot(bytes32[] memory leaves) internal pure returns (bytes32) {
            if (leaves.length == 0) return keccak256(abi.encodePacked());
            if (leaves.length == 1) return leaves[0];
            // Simple balanced tree for powers of 2
            bytes32[] memory level = leaves;
            while (level.length > 1) {
                bytes32[] memory next = new bytes32[](level.length / 2);
                for (uint256 i = 0; i < level.length / 2; i++) {
                    next[i] = keccak256(abi.encodePacked(level[2 * i], level[2 * i + 1]));
                }
                level = next;
            }
            return level[0];
        }

        function getProof(bytes32[] memory leaves, bytes32 target) internal pure returns (bytes32[] memory proof) {
            // Simplified: only works for 2-leaf trees
            require(leaves.length == 2, "only 2-leaf trees supported");
            if (leaves[0] == target) {
                return new bytes32[](1).push(leaves[1]);
            } else {
                return new bytes32[](1).push(leaves[0]);
            }
        }
    }
}
