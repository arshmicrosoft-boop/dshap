// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {Test} from "forge-std/Test.sol";
import {MerkleProof} from "@openzeppelin/contracts/utils/cryptography/MerkleProof.sol";
import {DatasetRegistry} from "../src/DatasetRegistry.sol";
import {VerifiableDataEscrow} from "../src/VerifiableDataEscrow.sol";
import {IStylusVerifier} from "../src/IStylusVerifier.sol";
import {MockERC20} from "./mocks/MockERC20.sol";
import {MockStylusVerifier} from "./mocks/MockStylusVerifier.sol";
import {OzMerkle} from "./utils/OzMerkle.sol";

/**
 * @notice Solidity <-> Stylus interop for `VerifiableDataEscrow`.
 *
 * The deployed verifier is a WASM program on Arbitrum; these tests substitute
 * `MockStylusVerifier`, which implements the same interface in Solidity. So they
 * prove the *wiring* — selection, fallback, event, and that the honest path
 * agrees with `MerkleProof.verify` — and deliberately prove nothing about gas or
 * about what the WASM program computes. Those are covered by the Rust test suite
 * and by `BENCHMARKS.md` respectively.
 */
contract StylusInteropTest is Test {
    MockERC20 internal token;
    DatasetRegistry internal registry;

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

    bytes32 internal datasetRoot = keccak256("stylus-interop-dataset");
    bytes32 internal datasetId;
    uint256 internal expiry;

    bytes32[] internal leaves;
    uint256[3] internal bps = [uint256(6000), 3000, 1000];

    event ProofVerified(bool viaStylus, uint256 proofLength);

    function setUp() public {
        token = new MockERC20("Reward", "RWD", 18);
        token.mint(depositor, BUDGET * 8);

        address[3] memory accounts = [contributorA, contributorB, contributorC];
        for (uint256 i = 0; i < accounts.length; i++) {
            leaves.push(OzMerkle.computeLeaf(i, accounts[i], bps[i]));
        }

        registry = new DatasetRegistry(CHALLENGE, MIN_BOND, registryOwner, registryOwner);
        vm.deal(submitter, 1 ether);
        vm.prank(submitter);
        datasetId = registry.registerDataset{value: MIN_BOND}(datasetRoot, CHALLENGE);

        expiry = block.timestamp + 30 days;
    }

    // ---------------------------------------------------------------- helpers

    function _finalize() internal {
        vm.warp(block.timestamp + CHALLENGE);
        registry.finalizeDataset(datasetId);
    }

    function _deploy(address stylusVerifier) internal returns (VerifiableDataEscrow e) {
        e = new VerifiableDataEscrow(
            address(registry),
            datasetId,
            datasetRoot,
            OzMerkle.root(leaves),
            address(token),
            BUDGET,
            expiry,
            GRACE,
            depositor,
            stylusVerifier
        );
        vm.startPrank(depositor);
        token.approve(address(e), BUDGET);
        e.deposit();
        vm.stopPrank();
    }

    function _account(uint256 index) internal view returns (address) {
        if (index == 0) return contributorA;
        if (index == 1) return contributorB;
        return contributorC;
    }

    // ------------------------------------------------- 1. Stylus path succeeds

    function test_StylusSet_ClaimSucceedsViaStylus() public {
        MockStylusVerifier verifier = new MockStylusVerifier(MockStylusVerifier.Mode.Honest);
        VerifiableDataEscrow e = _deploy(address(verifier));
        assertTrue(e.useStylus(), "useStylus must reflect the configured address");

        _finalize();

        bytes32[] memory proof = OzMerkle.proof(leaves, 0);
        uint256 before = token.balanceOf(contributorA);

        vm.expectEmit(true, true, true, true, address(e));
        emit ProofVerified(true, proof.length);
        e.claim(0, contributorA, bps[0], proof);

        assertEq(token.balanceOf(contributorA) - before, (BUDGET * 6000) / 10_000);
        assertTrue(e.isClaimed(0));
    }

    // ---------------------------------------------- 2. zero address => Solidity

    function test_ZeroAddress_FallsBackToSolidity() public {
        VerifiableDataEscrow e = _deploy(address(0));
        assertFalse(e.useStylus(), "no verifier configured => Solidity path only");

        _finalize();

        bytes32[] memory proof = OzMerkle.proof(leaves, 1);
        vm.expectEmit(true, true, true, true, address(e));
        emit ProofVerified(false, proof.length);
        e.claim(1, contributorB, bps[1], proof);

        assertTrue(e.isClaimed(1));
        assertEq(e.totalClaimedBps(), 3000);
    }

    // ------------------------------------------- 3. both paths fail => revert

    function test_BothPathsFail_Reverts() public {
        // A verifier that always returns false is the "disagrees" case; the
        // Solidity fallback then gets an invalid proof and must reject.
        MockStylusVerifier verifier = new MockStylusVerifier(MockStylusVerifier.Mode.AlwaysFalse);
        VerifiableDataEscrow e = _deploy(address(verifier));
        _finalize();

        // Wrong bps => the leaf no longer matches the committed tree.
        bytes32[] memory proof = OzMerkle.proof(leaves, 0);
        vm.expectRevert(VerifiableDataEscrow.InvalidProof.selector);
        e.claim(0, contributorA, 5999, proof);

        assertFalse(e.isClaimed(0));
    }

    // ------------------------------------- 4. reverting verifier => fallback

    function test_RevertingVerifier_FallsBackToSolidity() public {
        MockStylusVerifier verifier = new MockStylusVerifier(MockStylusVerifier.Mode.AlwaysRevert);
        VerifiableDataEscrow e = _deploy(address(verifier));
        _finalize();

        bytes32[] memory proof = OzMerkle.proof(leaves, 2);
        vm.expectEmit(true, true, true, true, address(e));
        emit ProofVerified(false, proof.length);
        e.claim(2, contributorC, bps[2], proof);

        assertTrue(e.isClaimed(2));
    }

    /// A reverting verifier must not be able to *reject* a valid claim. This is
    /// the availability property: fallback is reached because gas is bounded.
    function test_RevertingVerifier_DoesNotBlockAllClaims() public {
        MockStylusVerifier verifier = new MockStylusVerifier(MockStylusVerifier.Mode.AlwaysRevert);
        VerifiableDataEscrow e = _deploy(address(verifier));
        _finalize();

        for (uint256 i = 0; i < 3; i++) {
            e.claim(i, _account(i), bps[i], OzMerkle.proof(leaves, i));
        }
        assertEq(e.totalClaimedBps(), 10_000);
        assertEq(token.balanceOf(contributorA), (BUDGET * 6000) / 10_000);
        assertEq(token.balanceOf(contributorB), (BUDGET * 3000) / 10_000);
        assertEq(token.balanceOf(contributorC), (BUDGET * 1000) / 10_000);
    }

    // ---------------------------------------- 5. honest verifier == Solidity

    /// Differential test over a wider, unbalanced tree (5 leaves, so one level
    /// has a promoted node and proofs differ in length). Whatever the Stylus
    /// program claims must equal `MerkleProof.verify`, so the escrow's two paths
    /// cannot diverge.
    function testFuzz_HonestVerifier_AgreesWithMerkleProof(
        uint256 seed,
        uint256 indexSeed,
        uint256 bpsSeed
    ) public {
        uint256 n = 1 + (seed % 12);
        bytes32[] memory fuzzLeaves = new bytes32[](n);
        for (uint256 i = 0; i < n; i++) {
            fuzzLeaves[i] = OzMerkle.computeLeaf(i, address(uint160(uint256(keccak256(abi.encode(seed, i))))), 1 + i);
        }

        bytes32 root = OzMerkle.root(fuzzLeaves);
        uint256 idx = indexSeed % n;
        bytes32[] memory proof = OzMerkle.proof(fuzzLeaves, idx);

        // A second candidate leaf that is almost always *not* in the tree, so the
        // fuzz run exercises the reject path too.
        uint256 badBps = 1 + (bpsSeed % 9_999);

        bytes32[] memory candidate = new bytes32[](2);
        candidate[0] = fuzzLeaves[idx];
        candidate[1] =
            keccak256(bytes.concat(keccak256(abi.encode(idx, address(uint160(badBps + 1)), badBps + 1))));

        MockStylusVerifier verifier = new MockStylusVerifier(MockStylusVerifier.Mode.Honest);
        for (uint256 c = 0; c < candidate.length; c++) {
            bool stylusSays = verifier.verify_oz_proof(root, candidate[c], proof);
            bool soliditySays = MerkleProof.verify(proof, root, candidate[c]);
            assertEq(stylusSays, soliditySays, "verifier disagrees with MerkleProof.verify");
        }
    }

    // ------------------------------------------- 6. documented trust boundary

    /// @notice Pins the hazard rather than hiding it.
    ///
    /// A verifier that returns `true` unconditionally makes the escrow accept a
    /// proof the Solidity verifier would reject. That is inherent to skipping
    /// the Solidity check on success, which is the only reason to use the
    /// verifier at all. The mitigation is that `stylusVerifier` is immutable and
    /// chosen at deployment; deployments unwilling to trust a verifier must pass
    /// `address(0)`.
    ///
    /// If this test ever fails because the escrow started double-checking the
    /// Stylus answer, the gas numbers in `BENCHMARKS.md` are measuring the wrong
    /// thing.
    function test_UnconditionalTrueVerifier_AdmitsInvalidProof() public {
        MockStylusVerifier verifier = new MockStylusVerifier(MockStylusVerifier.Mode.AlwaysTrue);
        VerifiableDataEscrow e = _deploy(address(verifier));
        _finalize();

        bytes32[] memory proof = OzMerkle.proof(leaves, 0);
        bytes32 forgedLeaf = e.computeLeaf(0, contributorA, 9_999);
        assertFalse(
            MerkleProof.verify(proof, OzMerkle.root(leaves), forgedLeaf),
            "precondition: Solidity rejects the forged leaf"
        );

        // 9999 bps would also breach TOTAL_BPS after the other claims, so claim
        // the forged value first, on a fresh escrow with the same tree.
        e.claim(0, contributorA, 9_999, proof);

        assertTrue(e.isClaimed(0));
        assertEq(e.totalClaimedBps(), 9_999);
    }

    // ------------------------------------------------- 7. leaf format parity

    /// @notice The Rust `compute_oz_leaf_hash` pins this exact value
    ///         (`crates/dshap-stylus/src/keccak_merkle.rs`,
    ///         `leaf_hash_matches_pinned_solidity_value`), computed with
    ///         `cast keccak` from the ABI encoding. If either side changes the
    ///         leaf layout, one of the two tests fails.
    function test_ComputeLeaf_MatchesRustPinnedVector() public {
        VerifiableDataEscrow e = _deploy(address(0));
        bytes32 got = e.computeLeaf(3, address(0x1111111111111111111111111111111111111111), 2500);
        assertEq(
            got,
            bytes32(0x9b0bf6d0366ee6f457abe7d6e95c8b1ab812a89ce893234932c833c8ccd429fd),
            "leaf layout drifted from the Rust pinned vector"
        );
    }

    /// The interface added for the interop must be the one the escrow calls:
    /// swapping in a verifier whose honest path returns a different answer would
    /// silently change payouts. Guard the selector.
    function test_StylusVerifierSelectorIsStable() public {
        assertEq(
            IStylusVerifier.verify_oz_proof.selector,
            bytes4(keccak256("verify_oz_proof(bytes32,bytes32,bytes32[])")),
            "selector changed => IStylusVerifier.sol no longer matches the Rust ABI"
        );
    }
}
