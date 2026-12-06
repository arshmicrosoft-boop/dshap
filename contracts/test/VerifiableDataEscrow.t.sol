// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "forge-std/Test.sol";
import "./mocks/MockERC20.sol";
import "../src/VerifiableDataEscrow.sol";
import "../src/DatasetRegistry.sol";
import "../src/IDatasetRegistry.sol";

contract VerifiableDataEscrowTest is Test {
    MockERC20 public token;
    VerifiableDataEscrow public escrow;
    DatasetRegistry public registry;

    address owner = address(0x1234);
    address contributorA = address(0x5678);
    address contributorB = address(0x9abc);

    bytes32 datasetId = keccak256("dataset-1");
    uint256 totalPool = 1_000_000 * 10**18;
    uint256 totalShapleyBps = 10_000;
    uint256 claimDeadline = block.timestamp + 365 days;

    // Leaves for two contributors:
    // A: 6000 bps, B: 4000 bps
    bytes32 leafA;
    bytes32 leafB;
    bytes32[] public proofA;
    bytes32[] public proofB;

    function setUp() public {
        token = new MockERC20("Test Token", "TST", 18);
        token.mint(owner, totalPool);

        // Build a 2-leaf Merkle tree (OpenZeppelin sorts each pair).
        leafA = keccak256(abi.encode(contributorA, datasetId, 6000));
        leafB = keccak256(abi.encode(contributorB, datasetId, 4000));
        bytes32 root = computeRoot([leafA, leafB]);

        proofA = getProof([leafA, leafB], leafA);
        proofB = getProof([leafA, leafB], leafB);

        // Deploy a registry for the escrow to gate claims against,
        // and register the dataset with the committed root.
        registry = new DatasetRegistry();
        registry.registerDataset(datasetId, root, owner);

        escrow = new VerifiableDataEscrow(
            root,
            datasetId,
            IDatasetRegistry(address(registry)),
            address(token),
            totalPool,
            totalShapleyBps,
            claimDeadline
        );

        // Deposit the full pool as the owner (approve and deposit in one prank).
        vm.startPrank(owner);
        token.approve(address(escrow), totalPool);
        escrow.deposit(totalPool);
        vm.stopPrank();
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
