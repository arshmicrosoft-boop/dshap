// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "forge-std/Test.sol";
import "@openzeppelin/contracts/token/ERC20/MockERC20.sol";
import "../src/DatasetRegistry.sol";
import "../src/VerifiableDataEscrow.sol";

contract ProvenanceTest is Test {
    MockERC20 public token;
    DatasetRegistry public registry;
    VerifiableDataEscrow public escrow;

    address owner = address(0x1234);
    address contributorA = address(0x5678);
    address contributorB = address(0x9abc);

    bytes32 public datasetId = keccak256("dataset-provenance-1");
    uint256 public totalPool = 1_000_000 * 10**18;
    uint256 public totalShapleyBps = 10_000;

    bytes32 public leafA;
    bytes32 public leafB;
    bytes32[] public proofA;
    bytes32[] public proofB;

    function setUp() public {
        token = new MockERC20("Test Token", "TST", 18);
        token.mint(owner, totalPool);

        registry = new DatasetRegistry();

        // Register dataset with an initial root (placeholder, updated later)
        vm.prank(owner);
        registry.registerDataset(datasetId, bytes32(0), owner);

        // Build a 2-leaf Merkle tree for escrow
        leafA = keccak256(abi.encode(contributorA, datasetId, 6000));
        leafB = keccak256(abi.encode(contributorB, datasetId, 4000));
        bytes32 root = computeRoot([leafA, leafB]);

        proofA = getProof([leafA, leafB], leafA);
        proofB = getProof([leafA, leafB], leafB);

        // Update the registry root (simulating Rust engine commitment)
        vm.prank(owner);
        registry.updateRoot(datasetId, root, 7 days);

        // Deploy escrow with the committed root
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

    function test_registry_verifies_proof() public {
        bytes32 root = registry.getRoot(datasetId);
        assertEq(root, keccak256(abi.encodePacked(leafA, leafB)), "root mismatch");
        assertTrue(registry.verifyProof(datasetId, proofA, leafA));
        assertTrue(registry.verifyProof(datasetId, proofB, leafB));
    }

    function test_contributor_claims_via_registry() public {
        // Verify against registry root first
        bytes32 root = registry.getRoot(datasetId);
        assertTrue(registry.verifyProof(datasetId, proofA, leafA));

        uint256 before = token.balanceOf(contributorA);
        vm.prank(contributorA);
        escrow.claim(proofA, contributorA, datasetId, 6000);

        uint256 expected = (totalPool * 6000) / totalShapleyBps;
        assertEq(token.balanceOf(contributorA) - before, expected);
        assertTrue(escrow.hasClaimed(contributorA));
    }

    function test_double_claim_rejected() public {
        vm.prank(contributorA);
        escrow.claim(proofA, contributorA, datasetId, 6000);
        vm.expectRevert("already claimed");
        vm.prank(contributorA);
        escrow.claim(proofA, contributorA, datasetId, 6000);
    }

    function test_challenge_window() public {
        // Root was updated with 7 days challenge window
        assertFalse(registry.isChallenged(datasetId));

        vm.prank(contributorB); // anyone can challenge
        registry.challengeRoot(datasetId);
        assertTrue(registry.isChallenged(datasetId));

        // Owner resolves
        vm.prank(owner);
        registry.resolveChallenge(datasetId, false);
        assertFalse(registry.isChallenged(datasetId));
    }

    function test_invalid_proof_rejected() public {
        vm.expectRevert("invalid merkle proof");
        vm.prank(contributorA);
        // Use B's proof for A's claim
        escrow.claim(proofB, contributorA, datasetId, 6000);
    }

    // ---- Minimal Merkle helpers for testing ----

    function computeRoot(bytes32[] memory leaves) internal pure returns (bytes32) {
        if (leaves.length == 0) return keccak256(abi.encodePacked());
        if (leaves.length == 1) return leaves[0];
        bytes32[] memory level = leaves;
        while (level.length > 1) {
            require(level.length % 2 == 0, "odd leaves not supported in test");
            bytes32[] memory next = new bytes32[](level.length / 2);
            for (uint256 i = 0; i < level.length / 2; i++) {
                next[i] = keccak256(abi.encodePacked(level[2 * i], level[2 * i + 1]));
            }
            level = next;
        }
        return level[0];
    }

    function getProof(bytes32[] memory leaves, bytes32 target) internal pure returns (bytes32[] memory proof) {
        require(leaves.length == 2, "only 2-leaf trees supported in test");
        if (leaves[0] == target) {
            return new bytes32[](1).push(leaves[1]);
        } else {
            return new bytes32[](1).push(leaves[0]);
        }
    }
}
