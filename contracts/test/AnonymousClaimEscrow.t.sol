// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {Test} from "forge-std/Test.sol";
import {AnonymousClaimEscrow} from "../src/AnonymousClaimEscrow.sol";
import {MockERC20} from "./mocks/MockERC20.sol";
import {MockVerifier} from "./mocks/MockVerifier.sol";

/**
 * @notice The anonymous path proves non-disclosure rather than a named leaf, so
 *         these tests cover the nullifier, the recipient binding and the
 *         aggregate payout cap. They do *not* validate the circuit — the mock
 *         verifier is trusted here, and the real circuit is unaudited.
 */
contract AnonymousClaimEscrowTest is Test {
    MockERC20 internal token;
    MockVerifier internal verifier;
    AnonymousClaimEscrow internal escrow;

    address internal depositor = address(0xD0D);
    address internal contributor = address(0x101);

    uint256 internal constant POOL = 1_000 ether;
    bytes32 internal constant DATASET_ROOT = keccak256("anon-dataset-root");
    bytes32 internal constant DATASET_ID = keccak256("anon-dataset-id");
    bytes32 internal constant NULLIFIER = keccak256("nullifier-1");

    function setUp() public {
        token = new MockERC20("Reward", "RWD", 18);
        token.mint(depositor, POOL);
        verifier = new MockVerifier();

        escrow = new AnonymousClaimEscrow(
            address(verifier),
            address(token),
            DATASET_ROOT,
            DATASET_ID,
            POOL
        );

        vm.startPrank(depositor);
        token.approve(address(escrow), POOL);
        escrow.deposit(POOL);
        vm.stopPrank();
    }

    function test_anonymous_claim_pays_recipient() public {
        vm.expectCall(address(verifier), abi.encodeCall(MockVerifier.verify, (hex"c0ffee", _inputs(NULLIFIER, contributor, 6000))));
        escrow.claimAnonymous(hex"c0ffee", NULLIFIER, contributor, 6000);

        assertEq(token.balanceOf(contributor), (POOL * 6000) / 10_000);
        assertTrue(escrow.nullifierSpent(NULLIFIER));
        assertEq(escrow.totalClaimedBps(), 6000);
    }

    /// @dev The contract must build the 5 public inputs in the exact layout the
    ///      Noir circuit expects. A verifier pinned to that vector rejects any
    ///      other ordering.
    function test_claim_passes_expected_public_inputs() public {
        verifier.setExpectedInputs(_inputs(NULLIFIER, contributor, 6000));
        escrow.claimAnonymous(hex"c0ffee", NULLIFIER, contributor, 6000);
    }

    function test_claim_rejects_wrong_recipient_public_input() public {
        verifier.setExpectedInputs(_inputs(NULLIFIER, address(0xFEE), 6000));
        vm.expectRevert(AnonymousClaimEscrow.InvalidProof.selector);
        escrow.claimAnonymous(hex"c0ffee", NULLIFIER, contributor, 6000);
    }

    function test_double_spend_of_nullifier_reverts() public {
        escrow.claimAnonymous(hex"c0ffee", NULLIFIER, contributor, 6000);

        vm.expectRevert(AnonymousClaimEscrow.AlreadySpent.selector);
        escrow.claimAnonymous(hex"c0ffee", NULLIFIER, contributor, 6000);
    }

    function test_invalid_proof_reverts() public {
        verifier.setShouldVerify(false);
        vm.expectRevert(AnonymousClaimEscrow.InvalidProof.selector);
        escrow.claimAnonymous(hex"c0ffee", NULLIFIER, contributor, 6000);
    }

    function test_aggregate_bps_cap_blocks_over_payment() public {
        // Even if a buggy verifier accepted both, the second claim must not be
        // able to push total payouts past the pool.
        escrow.claimAnonymous(hex"aa", keccak256("n1"), contributor, 6000);

        vm.expectRevert(AnonymousClaimEscrow.ExceedsTotalBps.selector);
        escrow.claimAnonymous(hex"bb", keccak256("n2"), contributor, 6000);
    }

    function test_rejects_zero_or_out_of_range_bps() public {
        vm.expectRevert(AnonymousClaimEscrow.InvalidShapleyBps.selector);
        escrow.claimAnonymous(hex"c0ffee", NULLIFIER, contributor, 0);

        vm.expectRevert(AnonymousClaimEscrow.InvalidShapleyBps.selector);
        escrow.claimAnonymous(hex"c0ffee", NULLIFIER, contributor, 10_001);
    }

    function test_rejects_zero_recipient() public {
        vm.expectRevert(AnonymousClaimEscrow.ZeroAddress.selector);
        escrow.claimAnonymous(hex"c0ffee", NULLIFIER, address(0), 6000);
    }

    function _inputs(
        bytes32 nullifier,
        address recipient,
        uint256 bps
    ) internal pure returns (bytes32[] memory inputs) {
        inputs = new bytes32[](5);
        inputs[0] = DATASET_ROOT;
        inputs[1] = DATASET_ID;
        inputs[2] = nullifier;
        inputs[3] = bytes32(uint256(uint160(recipient)));
        inputs[4] = bytes32(bps);
    }

    // ------------------------------------------------------------- funding

    /// Deposits above the immutable pool would be unreachable: payouts are
    /// `totalPool * bps / 10000` and this contract has no sweep, so the surplus
    /// could never leave. Reject it at the door instead of stranding it.
    function test_deposit_rejects_more_than_the_pool() public {
        token.mint(address(0xBEEF), 10 ether);

        vm.startPrank(address(0xBEEF));
        token.approve(address(escrow), 10 ether);
        vm.expectRevert(
            abi.encodeWithSelector(
                AnonymousClaimEscrow.ExceedsTotalPool.selector, 1 ether, 0
            )
        );
        escrow.deposit(1 ether);
        vm.stopPrank();

        assertEq(escrow.totalDeposited(), POOL);
        assertEq(token.balanceOf(address(escrow)), POOL);
    }

    /// A second donor may top up only what is missing, and the cap is enforced
    /// against the running total rather than a single call.
    function test_deposit_allows_topping_up_to_the_pool() public {
        // Unfunded instance with room for exactly one more deposit.
        AnonymousClaimEscrow partiallyFunded = new AnonymousClaimEscrow(
            address(verifier),
            address(token),
            DATASET_ROOT,
            DATASET_ID,
            POOL
        );

        token.mint(address(0xBEEF), 2 * POOL);
        vm.startPrank(address(0xBEEF));
        token.approve(address(partiallyFunded), 2 * POOL);
        partiallyFunded.deposit(POOL / 2);
        partiallyFunded.deposit(POOL / 2);
        vm.expectRevert(
            abi.encodeWithSelector(AnonymousClaimEscrow.ExceedsTotalPool.selector, 1, 0)
        );
        partiallyFunded.deposit(1);
        vm.stopPrank();

        assertEq(partiallyFunded.totalDeposited(), POOL);
        assertEq(token.balanceOf(address(partiallyFunded)), POOL);
    }
}
