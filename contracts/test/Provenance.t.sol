// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "forge-std/Test.sol";
import "./mocks/MockERC20.sol";
import "../src/DatasetRegistry.sol";
import "../src/VerifiableDataEscrow.sol";
import "../src/IDatasetRegistry.sol";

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

        // The test contract is the Ownable owner of the registry.
        registry.registerDataset(datasetId, bytes32(0), owner);

        // Build a 2-leaf Merkle tree for escrow (OpenZeppelin sorts each pair).
        leafA = keccak256(abi.encode(contributorA, datasetId, 6000));
        leafB = keccak256(abi.encode(contributorB, datasetId, 4000));
        bytes32 root = computeRoot([leafA, leafB]);

        proofA = getProof([leafA, leafB], leafA);
        proofB = getProof([leafA, leafB], leafB);

        // Update the registry root (simulating Rust engine commitment).
        vm.prank(owner);
        registry.updateRoot(datasetId, root, 7 days);

        // Deploy escrow with the committed root.
        escrow = new VerifiableDataEscrow(
            root,
            datasetId,
            IDatasetRegistry(address(registry)),
            address(token),
            totalPool,
            totalShapleyBps,
            block.timestamp + 365 days
        );

        // Deposit the full pool as the owner (approve and deposit in one prank).
        vm.startPrank(owner);
        token.approve(address(escrow), totalPool);
        escrow.deposit(totalPool);
        vm.stopPrank();
    }

    function test_registry_verifies_proof() public {
        bytes32 root = registry.getRoot(datasetId);
        assertEq(root, computeRoot([leafA, leafB]), "root mismatch");
        assertTrue(registry.verifyProof(datasetId, proofA, leafA));
        assertTrue(registry.verifyProof(datasetId, proofB, leafB));
    }

    function test_contributor_claims_via_registry() public {
        // Verify against registry root first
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
        // Root was updated with a 7 day challenge window.
        assertFalse(registry.isChallenged(datasetId));

        vm.prank(contributorB); // anyone can challenge
        registry.challengeRoot(datasetId);
        assertTrue(registry.isChallenged(datasetId));

        // Only the registry owner (the test contract) can resolve.
        registry.resolveChallenge(datasetId, false);
        assertFalse(registry.isChallenged(datasetId));
    }

    function test_invalid_proof_rejected() public {
        vm.expectRevert("invalid merkle proof");
        vm.prank(contributorA);
        // Use B's proof for A's claim
        escrow.claim(proofB, contributorA, datasetId, 6000);
    }

    // ---- Minimal Merkle helpers (2-leaf trees), OZ-compatible sorted hashing ----

    function hashPair(bytes32 a, bytes32 b) internal pure returns (bytes32) {
        return a < b
            ? keccak256(abi.encodePacked(a, b))
            : keccak256(abi.encodePacked(b, a));
    }

    function computeRoot(bytes32[2] memory leaves) internal pure returns (bytes32) {
        return hashPair(leaves[0], leaves[1]);
    }

    function getProof(bytes32[2] memory leaves, bytes32 target)
        internal
        pure
        returns (bytes32[] memory proof)
    {
        proof = new bytes32[](1);
        proof[0] = leaves[0] == target ? leaves[1] : leaves[0];
    }
}
