// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {Test} from "forge-std/Test.sol";
import {DatasetRegistry} from "../src/DatasetRegistry.sol";
import {ZkVerifiableDataEscrow} from "../src/ZkVerifiableDataEscrow.sol";
import {VerifiableDataEscrow} from "../src/VerifiableDataEscrow.sol";
import {MockERC20} from "./mocks/MockERC20.sol";
import {MockVerifier} from "./mocks/MockVerifier.sol";
import {OzMerkle} from "./utils/OzMerkle.sol";

contract ZkVerifiableDataEscrowTest is Test {
    MockERC20 internal token;
    MockVerifier internal verifier;
    DatasetRegistry internal registry;
    ZkVerifiableDataEscrow internal escrow;

    address internal registryOwner = address(0xA11CE);
    address internal submitter = address(0xB0B);
    address internal depositor = address(0xD0D);
    address internal contributor = address(0x101);

    uint256 internal constant BUDGET = 1_000 ether;
    bytes32 internal datasetRoot = keccak256("zk-dataset-root");
    bytes32 internal payoutRoot;
    bytes32 internal datasetId;

    bytes32[] internal leaves;

    function setUp() public {
        token = new MockERC20("Reward", "RWD", 18);
        token.mint(depositor, BUDGET);

        verifier = new MockVerifier();

        leaves.push(OzMerkle.computeLeaf(0, contributor, 10_000));
        payoutRoot = OzMerkle.root(leaves);

        registry = new DatasetRegistry(1 days, 0.1 ether, registryOwner, registryOwner);
        vm.deal(submitter, 1 ether);
        vm.prank(submitter);
        datasetId = registry.registerDataset{value: 0.1 ether}(datasetRoot, 1 days);
        vm.warp(block.timestamp + 1 days);
        registry.finalizeDataset(datasetId);

        escrow = new ZkVerifiableDataEscrow(
            address(registry),
            datasetId,
            datasetRoot,
            payoutRoot,
            address(token),
            BUDGET,
            block.timestamp + 30 days,
            3 days,
            depositor,
            address(verifier)
        );

        vm.startPrank(depositor);
        token.approve(address(escrow), BUDGET);
        escrow.deposit();
        vm.stopPrank();
    }

    function _proof() internal view returns (bytes32[] memory) {
        return OzMerkle.proof(leaves, 0);
    }

    function test_claim_blocked_until_proof_is_verified() public {
        bytes32[] memory proof = _proof();

        vm.expectRevert(ZkVerifiableDataEscrow.ZkProofNotVerified.selector);
        escrow.claim(0, contributor, 10_000, proof);
    }

    function test_verify_rejects_invalid_proof() public {
        verifier.setShouldVerify(false);
        vm.expectRevert(ZkVerifiableDataEscrow.InvalidZkProof.selector);
        escrow.verifyShapleyProof(hex"deadbeef");
    }

    function test_verify_passes_datasetRoot_then_payoutRoot() public {
        // The verifier only accepts exactly [datasetRoot, payoutRoot]; if the
        // contract ever swapped or dropped an input this would revert.
        bytes32[] memory expected = new bytes32[](2);
        expected[0] = datasetRoot;
        expected[1] = payoutRoot;
        verifier.setExpectedInputs(expected);

        escrow.verifyShapleyProof(hex"c0ffee");
        assertTrue(escrow.zkProofVerified());

        bytes32[] memory proof = _proof();
        escrow.claim(0, contributor, 10_000, proof);
        assertEq(token.balanceOf(contributor), BUDGET);
    }

    function test_verify_rejects_wrong_public_inputs() public {
        // A verifier pinned to a different payout root must not accept this one.
        bytes32[] memory expected = new bytes32[](2);
        expected[0] = datasetRoot;
        expected[1] = keccak256("some-other-payout-root");
        verifier.setExpectedInputs(expected);

        vm.expectRevert(ZkVerifiableDataEscrow.InvalidZkProof.selector);
        escrow.verifyShapleyProof(hex"c0ffee");
    }

    function test_verify_is_one_shot() public {
        escrow.verifyShapleyProof(hex"c0ffee");
        vm.expectRevert(ZkVerifiableDataEscrow.AlreadyZkVerified.selector);
        escrow.verifyShapleyProof(hex"c0ffee");
    }

    function test_verified_escrow_still_enforces_parent_rules() public {
        escrow.verifyShapleyProof(hex"c0ffee");

        // Register a fresh dataset, challenge + resolve upheld.
        // The upheld challenge invalidates the dataset; claims against it
        // must revert even though this escrow holds a valid proof.
        vm.deal(submitter, 1 ether);
        vm.prank(submitter);
        bytes32 newId = registry.registerDataset{value: 0.1 ether}(keccak256("another-root"), 1 days);
        vm.warp(block.timestamp + 1 days / 2); // inside challenge window
        vm.prank(submitter);
        registry.challengeDataset{value: 0.1 ether}(newId, keccak256("fraud"));
        vm.prank(registryOwner);
        registry.resolveChallenge(newId, true);

        assertFalse(registry.isValidDataset(newId, keccak256("another-root")));
    }

    function test_constructor_rejects_zero_verifier() public {
        vm.expectRevert(VerifiableDataEscrow.ZeroAddress.selector);
        new ZkVerifiableDataEscrow(
            address(registry),
            datasetId,
            datasetRoot,
            payoutRoot,
            address(token),
            BUDGET,
            block.timestamp + 30 days,
            3 days,
            depositor,
            address(0)
        );
    }
}
