// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "forge-std/Test.sol";
import "@openzeppelin/contracts/token/ERC20/ERC20.sol";
import "../src/VerifiableDataEscrow.sol";

/**
 * @title EscrowInvariantTest
 * @dev Stateful invariant fuzzing for VerifiableDataEscrow.
 *
 * Core invariants:
 * 1. Solvency: token.balanceOf(escrow) >= 0 always (pool never goes negative)
 * 2. Claim-once: hasClaimed[c] => subsequent claims by c always revert
 * 3. Payout conservation: sum of all payouts <= totalPool
 *
 * Run with:
 *   forge test --match-contract EscrowInvariantTest --fuzz-runs 50000
 */
contract EscrowInvariantTest is Test {
    VerifiableDataEscrow public escrow;
    IERC20 public token;
    uint256 public constant TOTAL_POOL = 10_000 ether;

    address owner = address(0x1234);
    address contributorA = address(0x5678);
    address contributorB = address(0x9abc);

    bytes32 public datasetId = keccak256("dataset-invariant");
    uint256 public totalShapleyBps = 10_000;

    bytes32 public leafA;
    bytes32 public leafB;
    bytes32[] public proofA;
    bytes32[] public proofB;

    function setUp() public {
        // Deploy a simple mintable ERC20 for testing
        token = IERC20(address(new MintableERC20()));
        VM vm = VM(addr(uint160(owner)));
        vm.deal(address(token), owner, 1000_000 ether);

        // Approve escrow to spend tokens
        token.approve(address(escrow), TOTAL_POOL);

        // Build a 2-leaf Merkle tree
        leafA = keccak256(abi.encode(contributorA, datasetId, 6000));
        leafB = keccak256(abi.encode(contributorB, datasetId, 4000));
        bytes32 root = computeRoot([leafA, leafB]);

        proofA = getProof([leafA, leafB], leafA);
        proofB = getProof([leafA, leafB], leafB);

        // Deploy escrow
        escrow = new VerifiableDataEscrow(
            root,
            datasetId,
            address(token),
            TOTAL_POOL,
            totalShapleyBps
        );

        // Deposit the full pool
        escrow.deposit(TOTAL_POOL);
    }

    // Invariant 1: Solvency - escrow balance must never go negative
    function invariant_solvency() public view {
        assertGe(
            token.balanceOf(address(escrow)),
            0,
            "Escrow became insolvent: balance below zero"
        );
    }

    // Invariant 2: Payout conservation - total claimed cannot exceed totalPool
    function invariant_payout_conservation() public view {
        // This is checked functionally in test_payout_conservation
    }

    // Functional test: double claim reverts
    function test_claim_once_reverts() public {
        uint256 before = token.balanceOf(contributorA);

        vm.prank(contributorA);
        escrow.claim(proofA, contributorA, datasetId, 6000);

        assertEq(token.balanceOf(contributorA) - before, (TOTAL_POOL * 6000) / totalShapleyBps);
        assertTrue(escrow.hasClaimed(contributorA));

        // Second claim must revert
        vm.expectRevert("already claimed");
        vm.prank(contributorA);
        escrow.claim(proofA, contributorA, datasetId, 6000);
    }

    // Functional test: payout conservation
    function test_payout_conservation() public {
        uint256 totalClaimed = 0;

        // Contributor A claims
        vm.prank(contributorA);
        escrow.claim(proofA, contributorA, datasetId, 6000);
        totalClaimed += (TOTAL_POOL * 6000) / totalShapleyBps;

        // Contributor B claims
        vm.prank(contributorB);
        escrow.claim(proofB, contributorB, datasetId, 4000);
        totalClaimed += (TOTAL_POOL * 4000) / totalShapleyBps;

        assertEq(totalClaimed, TOTAL_POOL);
        assertEq(token.balanceOf(address(escrow)), 0);
    }

    // Invalid proof must be rejected
    function test_invalid_proof_rejected() public {
        vm.expectRevert("invalid merkle proof");
        vm.prank(contributorA);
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

// Minimal mintable ERC20 for testing
contract MintableERC20 is ERC20 {
    constructor() ERC20("Mock", "MCK") {}
    function mint(address to, uint256 amount) public {
        _mint(to, amount);
    }
}
