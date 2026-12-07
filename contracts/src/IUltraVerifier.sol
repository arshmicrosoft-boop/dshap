// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.20;

/**
 * @title IUltraVerifier
 * @notice Interface for a Noir-generated verifier (UltraHonk / UltraPLONK /
 *         Groth16) as produced by `nargo`/`bb` for `zk/src/main.nr`.
 *
 * @dev `verify` MUST return `false` for an invalid proof rather than reverting.
 *      Every caller in this repository treats a revert as a bug, not as a
 *      rejection: `require(verifier.verify(...))` would otherwise be
 *      indistinguishable from a reverting token or a broken deployment.
 */
interface IUltraVerifier {
    function verify(
        bytes calldata _proof,
        bytes32[] calldata _publicInputs
    ) external view returns (bool);
}
