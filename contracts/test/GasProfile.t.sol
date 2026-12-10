// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

import {Test} from "forge-std/Test.sol";
import {console2} from "forge-std/console2.sol";
import {MerkleProof} from "@openzeppelin/contracts/utils/cryptography/MerkleProof.sol";

/**
 * @title GasProfileTest
 * @notice Measures the *specific* EVM work that a Stylus verifier would replace.
 *
 * ## What this measures, and what it deliberately does not
 *
 * It measures `MerkleProof.verify` — the sorted-pair Keccak fold the escrow runs
 * on a payout claim — as a function of proof depth. That is the exact subroutine
 * `IStylusVerifier.verify_oz_proof` is asked to reproduce, so the two are
 * directly comparable: same inputs, same output, same tree shape.
 *
 * It does **not** measure a Stylus call. There is no Arbitrum node in this
 * repository's test environment, so the Stylus side of the comparison is recorded
 * as *pending* in `BENCHMARKS.md` rather than estimated. Publishing an estimate
 * as if it were a measurement is the failure mode this file exists to avoid.
 *
 * ## Why the depth sweep
 *
 * Payout trees are sized by contributor count, so "Stylus is cheaper" is only
 * meaningful per tree size. The sweep makes the crossover readable instead of
 * asserted.
 *
 * Run with:
 *     forge test --match-contract GasProfileTest --match-test test_ReportOzVerifyGas -vv
 */
contract GasProfileTest is Test {
    /// @dev 2^16 = 65 536 leaves, past any realistic payout tree. Deeper costs
    ///      ~4 MiB of monotonic test memory for values that are linear anyway.
    uint256 internal constant MAX_DEPTH = 16;

    /// @dev Sorted-pair Keccak costs 276 gas at every level, except 291 at
    ///      power-of-two memory boundaries. Bounding the *observed* marginal
    ///      instead of hard-coding a total is what makes the linearity claim
    ///      falsifiable: a regression making a level non-constant falls outside.
    uint256 internal constant MIN_MARGINAL = 270;
    uint256 internal constant MAX_MARGINAL = 300;

    /// @dev Build one complete tree and keep every level, so the proofs for each
    ///      depth are slices of the same tree. (Rebuilding per depth is what
    ///      pushes a sweep like this into MemoryOOG.)
    function _levels(uint256 depth) internal pure returns (bytes32[][] memory levels) {
        uint256 n = uint256(1) << depth;
        levels = new bytes32[][](depth + 1);

        levels[0] = new bytes32[](n);
        for (uint256 i = 0; i < n; i++) {
            levels[0][i] = keccak256(abi.encode("leaf", i));
        }

        for (uint256 d = 0; d < depth; d++) {
            uint256 m = levels[d].length / 2;
            levels[d + 1] = new bytes32[](m);
            for (uint256 i = 0; i < m; i++) {
                levels[d + 1][i] = _hashPair(levels[d][2 * i], levels[d][2 * i + 1]);
            }
        }
    }

    /// @dev Sibling path for leaf 0, truncated to `depth` levels. Because the
    ///      path always starts at index 0, the sibling at level `d` is `1`. The
    ///      general form is kept so the helper is not secretly specialised.
    function _proofAt(
        bytes32[][] memory levels,
        uint256 depth
    ) internal pure returns (bytes32[] memory proof) {
        proof = new bytes32[](depth);
        uint256 pos = 0;
        for (uint256 d = 0; d < depth; d++) {
            proof[d] = levels[d][pos ^ 1];
            pos /= 2;
        }
    }

    function _hashPair(bytes32 a, bytes32 b) internal pure returns (bytes32) {
        return a < b ? keccak256(abi.encodePacked(a, b)) : keccak256(abi.encodePacked(b, a));
    }

    /**
     * @notice Cost of the verification subroutine alone, per proof depth.
     * @dev `gasleft()` deltas around the call. Calldata and memory expansion for
     *      the `bytes32[]` argument are excluded: in a real claim they are paid
     *      once and are identical on both paths, so including them would flatter
     *      whichever path was measured second.
     */
    function test_ReportOzVerifyGas() public {
        bytes32[][] memory levels = _levels(MAX_DEPTH);
        bytes32 leaf = levels[0][0];

        console2.log("depth  MerkleProof.verify gas  marginal");

        uint256 previous;
        for (uint256 depth = 1; depth <= MAX_DEPTH; depth++) {
            // The tree truncated at `depth` has its own root, one level up from 0.
            bytes32 root = levels[depth][0];
            bytes32[] memory proof = _proofAt(levels, depth);

            // Precondition: the measured call must actually verify, otherwise the
            // numbers describe an early-return failure path and are meaningless.
            assertTrue(MerkleProof.verify(proof, root, leaf), "benchmark proof must verify");

            uint256 g = gasleft();
            bool ok = MerkleProof.verify(proof, root, leaf);
            uint256 used = g - gasleft();
            assertTrue(ok, "verification must still succeed under measurement");

            console2.log(depth, used);
            if (depth > 1) {
                uint256 marginal = used - previous;
                console2.log("       marginal:", marginal);
                assertGe(marginal, MIN_MARGINAL, "a level got cheaper than one Keccak fold");
                assertLe(marginal, MAX_MARGINAL, "a level got more expensive than one Keccak fold");
            }
            previous = used;
        }
    }

    /// @notice Sanity: a wrong leaf must be rejected, so the measured path is the
    ///         real one and not a constant-true short-circuit.
    function test_RejectsWrongLeaf() public {
        bytes32[][] memory levels = _levels(5);
        bytes32 root = levels[5][0];
        bytes32[] memory proof = _proofAt(levels, 5);

        assertTrue(MerkleProof.verify(proof, root, levels[0][0]));
        assertFalse(MerkleProof.verify(proof, root, levels[0][1]));
    }
}
