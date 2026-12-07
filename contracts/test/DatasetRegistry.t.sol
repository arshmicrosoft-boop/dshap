// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {Test} from "forge-std/Test.sol";
import {DatasetRegistry} from "../src/DatasetRegistry.sol";

contract DatasetRegistryTest is Test {
    // Re-declared so `vm.expectEmit` can reference it: Solidity only allows
    // emitting events declared in (or inherited by) the emitting contract.
    event DatasetRegistered(
        bytes32 indexed datasetId,
        bytes32 indexed root,
        address indexed submitter,
        uint256 challengeDeadline,
        uint256 bondAmount
    );

    DatasetRegistry internal registry;

    address internal owner = address(0xA11CE);
    address internal submitter = address(0xB0B);
    address internal otherSubmitter = address(0xCAFE);

    bytes32 internal constant ROOT = keccak256("dataset-root");
    uint256 internal constant MIN_DURATION = 1 days;
    uint256 internal constant MIN_BOND = 0.1 ether;

    function setUp() public {
        registry = new DatasetRegistry(MIN_DURATION, MIN_BOND, owner);
        vm.deal(submitter, 10 ether);
        vm.deal(otherSubmitter, 10 ether);
    }

    function _register(address as_) internal returns (bytes32 id) {
        vm.prank(as_);
        id = registry.registerDataset{value: MIN_BOND}(ROOT, MIN_DURATION);
    }

    function _registerAndFinalize(address as_) internal returns (bytes32 id) {
        id = _register(as_);
        vm.warp(block.timestamp + MIN_DURATION);
        registry.finalizeDataset(id);
    }

    // ---------------------------------------------------------------- register

    function test_register_stores_record_and_emits() public {
        vm.expectEmit(true, true, true, true);
        emit DatasetRegistered(
            keccak256(abi.encodePacked(ROOT, submitter, block.timestamp)),
            ROOT,
            submitter,
            block.timestamp + MIN_DURATION,
            MIN_BOND
        );

        bytes32 id = _register(submitter);

        (
            bytes32 root,
            address sub,
            uint256 registeredAt,
            uint256 deadline,
            uint256 bond,
            bool invalidated,
            bool finalized
        ) = registry.datasets(id);

        assertEq(root, ROOT);
        assertEq(sub, submitter);
        assertEq(registeredAt, block.timestamp);
        assertEq(deadline, block.timestamp + MIN_DURATION);
        assertEq(bond, MIN_BOND);
        assertFalse(invalidated);
        assertFalse(finalized);
        assertEq(address(registry).balance, MIN_BOND);
    }

    function test_register_rejects_zero_root() public {
        vm.prank(submitter);
        vm.expectRevert(DatasetRegistry.InvalidRoot.selector);
        registry.registerDataset{value: MIN_BOND}(bytes32(0), MIN_DURATION);
    }

    function test_register_rejects_short_challenge_duration() public {
        vm.prank(submitter);
        vm.expectRevert(DatasetRegistry.ChallengeDurationTooShort.selector);
        registry.registerDataset{value: MIN_BOND}(ROOT, MIN_DURATION - 1);
    }

    function test_register_rejects_insufficient_bond() public {
        vm.prank(submitter);
        vm.expectRevert(DatasetRegistry.InsufficientBond.selector);
        registry.registerDataset{value: MIN_BOND - 1}(ROOT, MIN_DURATION);
    }

    function test_register_rejects_repeat_of_same_root_by_same_submitter() public {
        _register(submitter);

        vm.prank(submitter);
        vm.expectRevert(DatasetRegistry.DatasetAlreadyExists.selector);
        registry.registerDataset{value: MIN_BOND}(ROOT, MIN_DURATION);
    }

    function test_same_root_from_different_submitters_yields_distinct_ids() public {
        bytes32 a = _register(submitter);
        bytes32 b = _register(otherSubmitter);
        assertTrue(a != b, "dataset ids must not collide across submitters");
    }

    // ---------------------------------------------------------------- finalize

    function test_finalize_reverts_inside_challenge_window() public {
        bytes32 id = _register(submitter);

        vm.expectRevert(DatasetRegistry.ChallengeWindowActive.selector);
        registry.finalizeDataset(id);

        vm.warp(block.timestamp + MIN_DURATION - 1);
        vm.expectRevert(DatasetRegistry.ChallengeWindowActive.selector);
        registry.finalizeDataset(id);
    }

    function test_finalize_refunds_bond_and_is_callable_by_anyone() public {
        bytes32 id = _register(submitter);
        uint256 before = submitter.balance;

        vm.warp(block.timestamp + MIN_DURATION);

        // Anyone can finalize: settlement must not depend on the submitter.
        vm.prank(otherSubmitter);
        registry.finalizeDataset(id);

        assertEq(submitter.balance, before + MIN_BOND);
        (, , , , uint256 bond, , bool finalized) = registry.datasets(id);
        assertEq(bond, 0);
        assertTrue(finalized);
    }

    function test_finalize_twice_reverts() public {
        bytes32 id = _registerAndFinalize(submitter);
        vm.expectRevert(DatasetRegistry.AlreadyFinalized.selector);
        registry.finalizeDataset(id);
    }

    function test_finalize_unknown_dataset_reverts() public {
        vm.expectRevert(DatasetRegistry.DatasetNotFound.selector);
        registry.finalizeDataset(keccak256("nope"));
    }

    // ------------------------------------------------------------- isValidDataset

    /// Regression: the first draft of `isValidDataset` returned true for a
    /// registered-but-unfinalized root, which would have let an escrow pay out
    /// while the challenge window was still open. Finalization is mandatory.
    function test_isValidDataset_false_before_finalization() public {
        bytes32 id = _register(submitter);
        assertFalse(
            registry.isValidDataset(id, ROOT),
            "claims must not be allowed during the challenge window"
        );

        vm.warp(block.timestamp + MIN_DURATION);
        registry.finalizeDataset(id);
        assertTrue(registry.isValidDataset(id, ROOT));
    }

    function test_isValidDataset_false_for_root_mismatch() public {
        bytes32 id = _registerAndFinalize(submitter);
        assertFalse(registry.isValidDataset(id, keccak256("other-root")));
    }

    function test_isValidDataset_false_for_unknown_id() public {
        assertFalse(registry.isValidDataset(keccak256("unknown"), ROOT));
    }

    function test_isValidDataset_false_after_invalidation() public {
        bytes32 id = _registerAndFinalize(submitter);
        assertTrue(registry.isValidDataset(id, ROOT));

        vm.prank(owner);
        registry.invalidateDataset(id, address(0));

        assertFalse(registry.isValidDataset(id, ROOT));
    }

    // ------------------------------------------------------------- invalidate

    function test_invalidate_forfeits_bond_to_recipient() public {
        bytes32 id = _register(submitter);
        address victim = address(0xD00D);

        vm.prank(owner);
        registry.invalidateDataset(id, victim);

        assertEq(victim.balance, MIN_BOND);
        (, , , , uint256 bond, bool invalidated, ) = registry.datasets(id);
        assertEq(bond, 0);
        assertTrue(invalidated);
    }

    function test_invalidate_defaults_bond_recipient_to_owner() public {
        bytes32 id = _register(submitter);

        vm.prank(owner);
        registry.invalidateDataset(id, address(0));

        assertEq(owner.balance, MIN_BOND);
    }

    function test_invalidate_only_owner() public {
        bytes32 id = _register(submitter);

        vm.prank(submitter);
        vm.expectRevert();
        registry.invalidateDataset(id, submitter);
    }

    function test_invalidate_twice_reverts() public {
        bytes32 id = _register(submitter);

        vm.startPrank(owner);
        registry.invalidateDataset(id, address(0));
        vm.expectRevert(DatasetRegistry.AlreadyInvalidated.selector);
        registry.invalidateDataset(id, address(0));
        vm.stopPrank();
    }

    function test_invalidate_works_after_finalization() public {
        // Fraud discovered after payout must still be able to stop claims.
        bytes32 id = _registerAndFinalize(submitter);

        vm.prank(owner);
        registry.invalidateDataset(id, address(0));

        assertFalse(registry.isValidDataset(id, ROOT));
        vm.expectRevert(DatasetRegistry.AlreadyInvalidated.selector);
        registry.finalizeDataset(id);
    }

    function test_cannot_finalize_invalidated_registration() public {
        bytes32 id = _register(submitter);

        vm.prank(owner);
        registry.invalidateDataset(id, address(0));

        vm.warp(block.timestamp + MIN_DURATION);
        vm.expectRevert(DatasetRegistry.AlreadyInvalidated.selector);
        registry.finalizeDataset(id);
    }

    // ------------------------------------------------------------------ fuzz

    function testFuzz_validity_requires_finalize_and_matching_root(
        bytes32 root,
        bytes32 wrongRoot,
        uint256 warpSeconds,
        uint256 bond
    ) public {
        vm.assume(root != bytes32(0));
        vm.assume(wrongRoot != root);
        vm.assume(warpSeconds <= 3650 days);
        bond = bound(bond, MIN_BOND, 100 ether);
        vm.deal(submitter, bond);

        vm.prank(submitter);
        bytes32 id = registry.registerDataset{value: bond}(root, MIN_DURATION);

        // Never valid before finalization, regardless of the root supplied.
        assertFalse(registry.isValidDataset(id, root));

        vm.warp(block.timestamp + warpSeconds);
        if (warpSeconds < MIN_DURATION) {
            vm.expectRevert(DatasetRegistry.ChallengeWindowActive.selector);
            registry.finalizeDataset(id);
            return;
        }

        uint256 before = submitter.balance;
        registry.finalizeDataset(id);

        assertEq(submitter.balance, before + bond);
        assertTrue(registry.isValidDataset(id, root));
        assertFalse(registry.isValidDataset(id, wrongRoot));
    }
}
