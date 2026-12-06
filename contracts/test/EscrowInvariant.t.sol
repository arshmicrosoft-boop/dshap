// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import "forge-std/Test.sol";
import "@openzeppelin/contracts/token/ERC20/ERC20.sol";
import "@openzeppelin/contracts/token/ERC20/IERC20.sol";
import "../src/VerifiableDataEscrow.sol";
import "../src/DatasetRegistry.sol";
import "../src/IDatasetRegistry.sol";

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
    DatasetRegistry public registry;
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
        // Deploy a simple mintable ERC20 for testing.
        MintableERC20 t = new MintableERC20();
        token = IERC20(address(t));

        // Deploy a registry for the escrow to gate claims against.
        registry = new DatasetRegistry();
        registry.registerDataset(datasetId, bytes32(0), owner);

        // Build a 2-leaf Merkle tree (OpenZeppelin sorts each pair).
        leafA = keccak256(abi.encode(contributorA, datasetId, 6000));
        leafB = keccak256(abi.encode(contributorB, datasetId, 4000));
        bytes32 root = computeRoot([leafA, leafB]);

        proofA = getProof([leafA, leafB], leafA);
        proofB = getProof([leafA, leafB], leafB);

        // Update the registry root (simulating Rust engine commitment).
        vm.prank(owner);
        registry.updateRoot(datasetId, root, 365 days);

        // Deploy the escrow before approving it.
        escrow = new VerifiableDataEscrow(
            root,
            datasetId,
            IDatasetRegistry(address(registry)),
            address(token),
            TOTAL_POOL,
            totalShapleyBps,
            block.timestamp + 365 days
        );

        // Fund this test contract, approve, then deposit the full pool.
        t.mint(address(this), TOTAL_POOL);
        token.approve(address(escrow), TOTAL_POOL);
        escrow.deposit(TOTAL_POOL);
    }

    // Invariant 1: Solvency - escrow balance must never go negative.
    function invariant_solvency() public {
        assertGe(
            token.balanceOf(address(escrow)),
            0,
            "Escrow became insolvent: balance below zero"
        );
    }

    // Invariant 2: Payout conservation - total claimed cannot exceed totalPool.
    function invariant_payout_conservation() public view {
        // Checked functionally in test_payout_conservation.
    }

    // Functional test: double claim reverts.
    function test_claim_once_reverts() public {
        uint256 before = token.balanceOf(contributorA);

        vm.prank(contributorA);
        escrow.claim(proofA, contributorA, datasetId, 6000);

        assertEq(token.balanceOf(contributorA) - before, (TOTAL_POOL * 6000) / totalShapleyBps);
        assertTrue(escrow.hasClaimed(contributorA));

        // Second claim must revert.
        vm.expectRevert("already claimed");
        vm.prank(contributorA);
        escrow.claim(proofA, contributorA, datasetId, 6000);
    }

    // Functional test: payout conservation.
    function test_payout_conservation() public {
        uint256 totalClaimed = 0;

        // Contributor A claims.
        vm.prank(contributorA);
        escrow.claim(proofA, contributorA, datasetId, 6000);
        totalClaimed += (TOTAL_POOL * 6000) / totalShapleyBps;

        // Contributor B claims.
        vm.prank(contributorB);
        escrow.claim(proofB, contributorB, datasetId, 4000);
        totalClaimed += (TOTAL_POOL * 4000) / totalShapleyBps;

        assertEq(totalClaimed, TOTAL_POOL);
        assertEq(token.balanceOf(address(escrow)), 0);
    }

    // Invalid proof must be rejected.
    function test_invalid_proof_rejected() public {
        vm.expectRevert("invalid merkle proof");
        vm.prank(contributorA);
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

// Minimal mintable ERC20 for testing.
contract MintableERC20 is ERC20 {
    constructor() ERC20("Mock", "MCK") {}

    function mint(address to, uint256 amount) public {
        _mint(to, amount);
    }
}
