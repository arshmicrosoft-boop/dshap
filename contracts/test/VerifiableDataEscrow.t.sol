// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {Test} from "forge-std/Test.sol";
import {IERC20} from "@openzeppelin/contracts/token/ERC20/IERC20.sol";
import {DatasetRegistry} from "../src/DatasetRegistry.sol";
import {VerifiableDataEscrow} from "../src/VerifiableDataEscrow.sol";
import {MockERC20} from "./mocks/MockERC20.sol";
import {FeeOnTransferERC20} from "./mocks/FeeOnTransferERC20.sol";
import {ReentrantERC20} from "./mocks/ReentrantERC20.sol";
import {OzMerkle} from "./utils/OzMerkle.sol";

contract VerifiableDataEscrowTest is Test {
    MockERC20 internal token;
    DatasetRegistry internal registry;
    VerifiableDataEscrow internal escrow;

    address internal registryOwner = address(0xA11CE);
    address internal submitter = address(0xB0B);
    address internal depositor = address(0xD0D);
    address internal contributorA = address(0x101);
    address internal contributorB = address(0x102);
    address internal contributorC = address(0x103);

    uint256 internal constant BUDGET = 10_000 ether;
    uint256 internal constant MIN_BOND = 0.1 ether;
    uint256 internal constant CHALLENGE = 1 days;
    uint256 internal constant GRACE = 3 days;

    bytes32 internal datasetRoot = keccak256("payout-root-do-not-reuse");
    bytes32 internal datasetId;
    uint256 internal expiry;

    bytes32[] internal leaves;
    uint256[3] internal bps = [uint256(6000), 3000, 1000];

    function setUp() public {
        token = new MockERC20("Reward", "RWD", 18);
        // Fund enough for the main escrow deposit plus a second escrow used by
        // tests that deploy their own instance.
        token.mint(depositor, BUDGET * 2);

        address[3] memory accounts = [contributorA, contributorB, contributorC];
        for (uint256 i = 0; i < accounts.length; i++) {
            leaves.push(OzMerkle.computeLeaf(i, accounts[i], bps[i]));
        }

        registry = new DatasetRegistry(CHALLENGE, MIN_BOND, registryOwner, registryOwner);

        vm.deal(submitter, 1 ether);
        vm.prank(submitter);
        datasetId = registry.registerDataset{value: MIN_BOND}(datasetRoot, CHALLENGE);

        expiry = block.timestamp + 30 days;
        escrow = new VerifiableDataEscrow(
            address(registry),
            datasetId,
            datasetRoot,
            OzMerkle.root(leaves),
            address(token),
            BUDGET,
            expiry,
            GRACE,
            depositor,
            address(0)
        );

        vm.startPrank(depositor);
        token.approve(address(escrow), BUDGET);
        escrow.deposit();
        vm.stopPrank();
    }

    // ---------------------------------------------------------------- helpers

    function _finalize() internal {
        vm.warp(block.timestamp + CHALLENGE);
        registry.finalizeDataset(datasetId);
    }

    function _account(uint256 index) internal view returns (address) {
        if (index == 0) return contributorA;
        if (index == 1) return contributorB;
        return contributorC;
    }

    function _claim(uint256 index) internal {
        bytes32[] memory proof = OzMerkle.proof(leaves, index);
        escrow.claim(index, _account(index), bps[index], proof);
    }

    // ------------------------------------------------------------ happy path

    function test_claim_pays_proportional_to_committed_bps() public {
        _finalize();

        uint256 before = token.balanceOf(contributorA);
        _claim(0);

        assertEq(token.balanceOf(contributorA) - before, (BUDGET * 6000) / 10_000);
        assertTrue(escrow.isClaimed(0));
        assertEq(escrow.totalClaimedBps(), 6000);
        assertEq(escrow.totalClaimedAmount(), (BUDGET * 6000) / 10_000);
    }

    function test_all_claims_drain_exactly_the_budget() public {
        _finalize();

        _claim(0);
        _claim(1);
        _claim(2);

        assertEq(token.balanceOf(address(escrow)), 0);
        assertEq(escrow.totalClaimedBps(), 10_000);
        assertEq(escrow.totalClaimedAmount(), BUDGET);
    }

    function test_claim_is_permissionless_and_always_pays_the_committed_account() public {
        _finalize();

        // A relayer submits the proof; the payout still goes to the leaf's
        // committed account, never to the caller.
        address relayer = address(0xFEE);
        bytes32[] memory proof = OzMerkle.proof(leaves, 1);
        vm.prank(relayer);
        escrow.claim(1, contributorB, 3000, proof);

        assertEq(token.balanceOf(contributorB), (BUDGET * 3000) / 10_000);
        assertEq(token.balanceOf(relayer), 0);
    }

    function test_zero_bps_leaf_can_be_marked_claimed_without_transfer() public {
        // Build a tree with a 0-bps leaf alongside a real one.
        bytes32[] memory tree = new bytes32[](2);
        tree[0] = OzMerkle.computeLeaf(0, contributorA, 10_000);
        tree[1] = OzMerkle.computeLeaf(1, contributorB, 0);

        bytes32 id = _registerAndFinalizeNewRoot(OzMerkle.root(tree));
        VerifiableDataEscrow zeroEscrow = _deployWithRoot(id, OzMerkle.root(tree));

        bytes32[] memory proof = OzMerkle.proof(tree, 1);
        zeroEscrow.claim(1, contributorB, 0, proof);

        assertTrue(zeroEscrow.isClaimed(1));
        assertEq(zeroEscrow.totalClaimedAmount(), 0);
        assertEq(token.balanceOf(address(zeroEscrow)), BUDGET);
    }

    // --------------------------------------------------------------- rejections

    function test_double_claim_reverts() public {
        _finalize();
        _claim(0);

        bytes32[] memory proof = OzMerkle.proof(leaves, 0);
        vm.expectRevert(VerifiableDataEscrow.AlreadyClaimed.selector);
        escrow.claim(0, contributorA, bps[0], proof);
    }

    function test_forged_proof_reverts() public {
        _finalize();

        bytes32[] memory bad = new bytes32[](1);
        bad[0] = bytes32(uint256(0xDEAD));

        vm.expectRevert(VerifiableDataEscrow.InvalidProof.selector);
        escrow.claim(0, contributorA, 6000, bad);
    }

    function test_inflated_bps_reverts() public {
        _finalize();
        bytes32[] memory proof = OzMerkle.proof(leaves, 0);

        vm.expectRevert(VerifiableDataEscrow.InvalidProof.selector);
        escrow.claim(0, contributorA, 9000, proof);
    }

    function test_swapped_index_reverts() public {
        _finalize();
        bytes32[] memory proof = OzMerkle.proof(leaves, 0);

        // Same account and bps, different index -> different leaf.
        vm.expectRevert(VerifiableDataEscrow.InvalidProof.selector);
        escrow.claim(7, contributorA, 6000, proof);
    }

    function test_claim_before_finalization_reverts() public {
        // This is the regression test for the proposal's `isValidDataset`,
        // which returned true for an unfinalized registration.
        bytes32[] memory proof = OzMerkle.proof(leaves, 0);

        vm.expectRevert(VerifiableDataEscrow.InvalidDataset.selector);
        escrow.claim(0, contributorA, 6000, proof);
    }

    function test_claim_after_invalidation_reverts() public {
        // Challenge during the window, then resolve upheld (replaces old
        // invalidateDataset). Claims are blocked while Invalidated.
        vm.deal(contributorC, 1 ether);
        vm.warp(block.timestamp + CHALLENGE / 2); // inside challenge window
        vm.prank(contributorC);
        registry.challengeDataset{value: MIN_BOND}(datasetId, keccak256("fraud"));
        vm.prank(registryOwner);
        registry.resolveChallenge(datasetId, true);

        bytes32[] memory proof = OzMerkle.proof(leaves, 0);
        vm.expectRevert(VerifiableDataEscrow.InvalidDataset.selector);
        escrow.claim(0, contributorA, 6000, proof);
    }

    function test_claim_after_expiry_reverts() public {
        _finalize();
        vm.warp(expiry + 1);

        bytes32[] memory proof = OzMerkle.proof(leaves, 0);
        vm.expectRevert(VerifiableDataEscrow.ClaimWindowClosed.selector);
        escrow.claim(0, contributorA, 6000, proof);
    }

    function test_claim_before_deposit_reverts() public {
        _finalize();
        // An escrow that exists but has never been deposited into: claim must
        // reject with NotDeposited before any other check runs.
        VerifiableDataEscrow empty = _deployWithoutDeposit(datasetId, OzMerkle.root(leaves));

        bytes32[] memory proof = OzMerkle.proof(leaves, 0);
        vm.expectRevert(VerifiableDataEscrow.NotDeposited.selector);
        empty.claim(0, contributorA, 6000, proof);
    }

    /// @dev Second-preimage guard: a root built from a *single-hashed* leaf must
    ///      not be payable, because `claim` recomputes the double-hashed leaf.
    function test_single_hashed_leaf_is_not_accepted() public {
        bytes32 single = keccak256(abi.encode(uint256(0), contributorA, uint256(10_000)));

        bytes32 id = _registerAndFinalizeNewRoot(single);
        VerifiableDataEscrow legacy = _deployWithRoot(id, single);

        bytes32[] memory empty = new bytes32[](0);
        vm.expectRevert(VerifiableDataEscrow.InvalidProof.selector);
        legacy.claim(0, contributorA, 10_000, empty);
    }

    // ------------------------------------------------------------------ deposit

    function test_deposit_twice_reverts() public {
        vm.prank(depositor);
        vm.expectRevert(VerifiableDataEscrow.AlreadyDeposited.selector);
        escrow.deposit();
    }

    function test_deposit_only_depositor() public {
        // A stranger must not be able to latch `isDeposited` with their own funds.
        token.mint(address(this), BUDGET);
        token.approve(address(escrow), BUDGET);

        vm.expectRevert(VerifiableDataEscrow.Unauthorized.selector);
        escrow.deposit();
    }

    // ------------------------------------------------------------------- sweep

    function test_sweep_only_depositor() public {
        vm.warp(expiry + GRACE + 1);
        vm.prank(address(0xBAD));
        vm.expectRevert(VerifiableDataEscrow.Unauthorized.selector);
        escrow.sweepUnclaimed(address(0xBAD));
    }

    function test_sweep_reverts_during_grace_period() public {
        vm.warp(expiry + GRACE);
        vm.prank(depositor);
        vm.expectRevert(VerifiableDataEscrow.GracePeriodActive.selector);
        escrow.sweepUnclaimed(depositor);
    }

    function test_sweep_returns_the_full_unclaimed_balance() public {
        _finalize();
        _claim(0); // 60% paid, 40% abandoned

        vm.warp(expiry + GRACE + 1);
        uint256 before = token.balanceOf(depositor);

        vm.prank(depositor);
        escrow.sweepUnclaimed(depositor);

        assertEq(token.balanceOf(depositor) - before, BUDGET - (BUDGET * 6000) / 10_000);
        assertEq(token.balanceOf(address(escrow)), 0);
    }

    function test_sweep_rejects_zero_recipient() public {
        vm.warp(expiry + GRACE + 1);
        vm.prank(depositor);
        vm.expectRevert(VerifiableDataEscrow.ZeroAddress.selector);
        escrow.sweepUnclaimed(address(0));
    }

    function test_sweep_after_everything_claimed_reverts_nothing_to_sweep() public {
        _finalize();
        _claim(0);
        _claim(1);
        _claim(2);

        vm.warp(expiry + GRACE + 1);
        vm.prank(depositor);
        vm.expectRevert(VerifiableDataEscrow.NothingToSweep.selector);
        escrow.sweepUnclaimed(depositor);
    }

    // -------------------------------------------------------------- constructor

    function test_constructor_rejects_zero_addresses() public {
        vm.expectRevert(VerifiableDataEscrow.ZeroAddress.selector);
        new VerifiableDataEscrow(
            address(0),
            datasetId,
            datasetRoot,
            keccak256("r"),
            address(token),
            BUDGET,
            expiry,
            GRACE,
            depositor,
            address(0)
        );

        vm.expectRevert(VerifiableDataEscrow.ZeroAddress.selector);
        new VerifiableDataEscrow(
            address(registry),
            datasetId,
            datasetRoot,
            keccak256("r"),
            address(0),
            BUDGET,
            expiry,
            GRACE,
            depositor,
            address(0)
        );

        vm.expectRevert(VerifiableDataEscrow.ZeroAddress.selector);
        new VerifiableDataEscrow(
            address(registry),
            datasetId,
            datasetRoot,
            keccak256("r"),
            address(token),
            BUDGET,
            expiry,
            GRACE,
            address(0),
            address(0)
        );
    }

    function test_constructor_rejects_zero_budget() public {
        vm.expectRevert(VerifiableDataEscrow.ZeroBudget.selector);
        new VerifiableDataEscrow(
            address(registry),
            datasetId,
            datasetRoot,
            keccak256("r"),
            address(token),
            0,
            expiry,
            GRACE,
            depositor,
            address(0)
        );
    }

    function test_constructor_rejects_past_expiry() public {
        vm.expectRevert(VerifiableDataEscrow.InvalidExpiry.selector);
        new VerifiableDataEscrow(
            address(registry),
            datasetId,
            datasetRoot,
            keccak256("r"),
            address(token),
            BUDGET,
            block.timestamp,
            GRACE,
            depositor,
            address(0)
        );
    }

    // ------------------------------------------------------- shared deployment

    function _registerAndFinalizeNewRoot(bytes32 root) internal returns (bytes32 id) {
        vm.prank(submitter);
        id = registry.registerDataset{value: MIN_BOND}(root, CHALLENGE);
        vm.warp(block.timestamp + CHALLENGE);
        registry.finalizeDataset(id);
    }

    function _deployWithRoot(bytes32 id, bytes32 root) internal returns (VerifiableDataEscrow e) {
        e = new VerifiableDataEscrow(
            address(registry),
            id,
            root,
            root,
            address(token),
            BUDGET,
            expiry,
            GRACE,
            depositor,
            address(0)
        );
        vm.startPrank(depositor);
        token.approve(address(e), BUDGET);
        e.deposit();
        vm.stopPrank();
    }

    /// @dev Deploys an escrow with matching roots but does NOT deposit, so that
    ///      claim() can be exercised against an empty escrow (NotDeposited).
    function _deployWithoutDeposit(bytes32 id, bytes32 root) internal returns (VerifiableDataEscrow e) {
        e = new VerifiableDataEscrow(
            address(registry),
            id,
            root,
            root,
            address(token),
            BUDGET,
            expiry,
            GRACE,
            depositor,
            address(0)
        );
    }

    // ------------------------------------------------------------ deposits

    /// A fee-on-transfer token must be rejected at deposit time, not discovered
    /// later when a claimant's transfer reverts for lack of funds. `isDeposited`
    /// latches forever and there is no top-up path, so a partial deposit would
    /// permanently under-fund the escrow.
    function test_deposit_rejects_a_fee_on_transfer_token() public {
        FeeOnTransferERC20 feeToken = new FeeOnTransferERC20("Fee", "FEE", 100); // 1%
        feeToken.mint(depositor, BUDGET);

        VerifiableDataEscrow feeEscrow = new VerifiableDataEscrow(
            address(registry),
            datasetId,
            datasetRoot,
            OzMerkle.root(leaves),
            address(feeToken),
            BUDGET,
            expiry,
            GRACE,
            depositor,
            address(0)
        );

        uint256 fee = (BUDGET * 100) / 10_000;

        vm.startPrank(depositor);
        feeToken.approve(address(feeEscrow), BUDGET);
        vm.expectRevert(
            abi.encodeWithSelector(
                VerifiableDataEscrow.UnexpectedDepositAmount.selector,
                BUDGET,
                BUDGET - fee
            )
        );
        feeEscrow.deposit();
        vm.stopPrank();

        // Nothing latched, nothing held.
        assertFalse(feeEscrow.isDeposited());
        assertEq(feeToken.balanceOf(address(feeEscrow)), 0);
    }

    /// The exact-amount check must not reject an ordinary token.
    function test_deposit_accepts_the_exact_amount() public {
        assertTrue(escrow.isDeposited());
        assertEq(token.balanceOf(address(escrow)), BUDGET);
    }
}

/**
 * @dev Reentrancy through the payout token itself. The token calls back into
 *      `claim` while `transfer` is still on the stack; the guard must reject it
 *      and, because state is written before the transfer, no second payout may
 *      land even if a future refactor drops the guard.
 */
contract VerifiableDataEscrowReentrancyTest is Test {
    ReentrantERC20 internal token;
    DatasetRegistry internal registry;
    VerifiableDataEscrow internal escrow;

    address internal registryOwner = address(0xA11CE);
    address internal submitter = address(0xB0B);
    address internal depositor = address(0xD0D);
    address internal attacker = address(0xBAD);

    uint256 internal constant BUDGET = 1_000 ether;
    bytes32 internal datasetRoot = keccak256("reentrancy-root");
    bytes32 internal datasetId;
    bytes32[] internal leaves;
    uint256 internal expiry;

    function setUp() public {
        token = new ReentrantERC20();
        token.mint(depositor, BUDGET);

        leaves.push(OzMerkle.computeLeaf(0, attacker, 10_000));

        registry = new DatasetRegistry(1 days, 0.1 ether, registryOwner, registryOwner);
        vm.deal(submitter, 1 ether);
        vm.prank(submitter);
        datasetId = registry.registerDataset{value: 0.1 ether}(datasetRoot, 1 days);
        vm.warp(block.timestamp + 1 days);
        registry.finalizeDataset(datasetId);

        expiry = block.timestamp + 30 days;
        escrow = new VerifiableDataEscrow(
            address(registry),
            datasetId,
            datasetRoot,
            OzMerkle.root(leaves),
            address(token),
            BUDGET,
            expiry,
            3 days,
            depositor,
            address(0)
        );

        vm.startPrank(depositor);
        token.approve(address(escrow), BUDGET);
        escrow.deposit();
        vm.stopPrank();
    }

    function test_reentrant_token_cannot_double_claim() public {
        bytes32[] memory proof = OzMerkle.proof(leaves, 0);
        bytes memory payload = abi.encodeWithSelector(
            VerifiableDataEscrow.claim.selector,
            0,
            attacker,
            uint256(10_000),
            proof
        );
        token.arm(address(escrow), address(escrow), payload);

        escrow.claim(0, attacker, 10_000, proof);

        assertTrue(token.reentryAttempted(), "token did not attempt reentry");
        assertFalse(token.reentrySucceeded(), "reentrancy was not blocked");
        assertEq(token.balanceOf(attacker), BUDGET);
        assertEq(token.balanceOf(address(escrow)), 0);
        assertEq(escrow.totalClaimedAmount(), BUDGET);
    }
}
